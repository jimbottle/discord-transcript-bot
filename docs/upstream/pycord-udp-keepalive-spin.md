# Draft upstream report: Pycord voice receive keep-alive on macOS

Status: DRAFT, not yet posted. Written by the agent for discord-transcript-bot-309;
a human reviews it and posts it under their own account at
https://github.com/Pycord-Development/pycord/issues/new. Adjust the tone before posting.

Rewritten 2026-12-17 around the root cause confirmed from a live session. Checked
against Pycord `master` on 2026-12-17 (PR #3159 merged as 9f7dd16 on 2026-12-07):
`discord/voice/gateway.py` still `sock_connect`s the voice socket in `ready()`, and
`discord/voice/receive/reader.py::UDPKeepAlive.run` still calls `sendto(packet,
(endpoint_ip, voice_port))` and `continue`s with no delay when it fails. Our pin
(`a61fdc9`) has the same code, except that its `delay` was `5000` (master: `5.0`).

---

**Title:** voice receive: `UDPKeepAlive` never sends on macOS (EISCONN) and spins a core retrying

### Summary

On macOS the voice-receive keep-alive fails on every send, and the failure path
retries with no delay, so a bot that is recording pins one CPU core for as long as
it records.

1. **The send can never succeed on macOS.** `VoiceWebSocket.ready()` connects the UDP
   socket to the voice server (`await self.loop.sock_connect(state.socket,
   (state.endpoint_ip, state.voice_port))`). `UDPKeepAlive.run` then sends with
   `vc._connection.socket.sendto(packet, (endpoint_ip, voice_port))`. On macOS (BSD
   sockets), `sendto` with a destination address on a connected UDP socket fails with
   `OSError: [Errno 56] Socket is already connected` (EISCONN), every time. Linux
   accepts it, which is presumably why this hasn't shown up there.

2. **The failure path is a tight loop.** On any exception the loop logs at DEBUG, calls
   `vc.wait_until_connected()` (which returns at once while connected) and `continue`s.
   With a send that always fails, that measured about 6,500 iterations a second and one
   core at 100%, with nothing logged at INFO or WARNING.

What we saw in production: a bot recording a silent channel used 100% of one core for
40+ minutes, which dropped to 0% on `stop_recording()` while it stayed connected. With
the failure logged at WARNING, a three-hour session showed the EISCONN failure from the
first second of recording to the last. So the keep-alive never sent a single packet on
macOS.

### Reproduction

The socket behaviour, plain Python on macOS:

```python
import socket

rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.bind(("127.0.0.1", 0))
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
tx.connect(rx.getsockname())
tx.send(b"x" * 8)  # delivered
tx.sendto(b"x" * 8, rx.getsockname())  # OSError: [Errno 56] Socket is already connected
```

The spin, with no Discord needed:

```python
import time
from unittest.mock import MagicMock
from discord.voice.receive.reader import UDPKeepAlive

client = MagicMock()
client.wait_until_connected.return_value = True
client.is_connected.return_value = True
client._connection.socket.sendto.side_effect = OSError(
    56, "Socket is already connected"
)

ka = UDPKeepAlive(client)
ka.start()
time.sleep(2)
ka.stop()
print(client._connection.socket.sendto.call_count)  # ~13,000 on an M-series Mac
```

### Suggested fix

```python
            try:
                # The socket is connected to the voice server in ready(), so send()
                # reaches the same address; sendto() with an address fails on macOS.
                vc._connection.socket.send(packet)
            except Exception as exc:
                _log.warning("Error while sending udp keep alive ...", exc_info=exc)
                vc.wait_until_connected()
                if not vc.is_connected():
                    break
                if self._end_thread.wait(1.0):  # back off instead of spinning
                    break
                continue
            else:
                self.counter += 1
                if self._end_thread.wait(self.delay):  # interruptible by stop()
                    break
```

We've run this shape as a runtime patch on macOS (keep-alive packets arrive, no
failures logged, idle CPU near 0%). Happy to open a PR if it's acceptable.

### Side observation (separate, not a CPU issue)

`JitterBuffer` with `pref_size=1` never releases the final packet of a burst until the
next packet for that SSRC arrives or the recording ends (`_pop_if_ready` requires
`len > pref_size`). For a transcription sink, that means the last 20 ms of every
utterance is delivered at the start of the speaker's next utterance. That's cosmetic
for audio and mildly confusing for sinks that segment speech.

---

## Checked and ruled out before writing this (for the reviewer)

Offline, with the real classes and synthetic RTP packets (`PacketRouter` +
`PacketDecoder` + `JitterBuffer` + `MultiDataEvent`), each of these measured 0.00
CPU-s over 2 s of silence afterwards, with the router parked in
`MultiDataEvent.wait()`:

- a clean burst
- a packet lost mid-burst
- resumed speech
- a duplicate packet
- a destroyed decoder
- a packet lost right at the tail

`SpeakingTimer`, `SinkEventRouter` (0.5 s timed `get`) and `SocketReader` (30 s timed
`select`) all block properly on the happy path. `SocketReader._do_run` has the same
retry-with-no-delay shape on its `select` error path (`continue` after
`ValueError/TypeError/OSError`). That would spin if `state.socket` were ever closed while
a listener is registered. We haven't reproduced it, and mention it only for completeness.

Live evidence in this repo: `.logs/bot.log` from the 2026-11-10 session (EISCONN every
second for three hours), and the 2026-12-17 solo session (same, plus thread dumps
showing every thread parked under the backoff patch).
