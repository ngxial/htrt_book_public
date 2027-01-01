# T3w — the one message that fires on download failure points at what is working

Appendix D §D.3 states it in four sentences. This is the derivation, from
three artefacts that corroborate each other:

- `../T-series/T3w/t3w-case_log.txt` — the case, before the fix
- `../T-series/T3w/d7_t3_log.txt` — the same failure, after the fix
- `../tools/D7_apply.py` — the fix itself

---

## The case

Change the download command from `wget` to `wget1` and run a round. The
expectation was that the worker would print the hint the source already
contained: that `wget` is not a built-in Windows program and needs to be on
`PATH`.

The behaviour was right. The message was not.

---

## What the worker printed

`t3w-case_log.txt`, lines 12–15:

```
[Win] Command: wget1 -q --connect-timeout=10 --read-timeout=30 --tries=3 -O scene_cache.bin http://192.168.1.107:8090/horse_scene.bin
'wget1' 不是內部或外部命令、可執行的程式或批次檔。
[Win] Download FAILED (wget exit code=1)
[Win] Also check that the server's HTTP port 8090 is reachable: http://192.168.1.107:8090/horse_scene.bin
```

The hint about `wget` does not appear. The only guidance the program offered
was to check port 8090 — **and port 8090 was fine**. It had served the scene
file in every other case in the set.

## Why the hint never fired

From `D7_apply.py`, the code as it stood:

```cpp
std::cerr << "[Win] Download FAILED (wget exit code=" << ret << ")" << std::endl;
if (ret == 9009) {
    std::cerr << "[Win] 9009 means the command was not found. wget is NOT a built-in"
              << " Windows program; put wget.exe on PATH, or run from the directory"
              << " that contains it." << std::endl;
}
std::cerr << "[Win] Also check that the server's HTTP port 8090 is reachable: "
          << url << std::endl;
```

The useful sentence sat behind `ret == 9009`. The observed code was **1**.

`system()` runs the command through `cmd.exe /c`. When `cmd.exe` cannot find
the command, it reports the error itself and exits **1**, not 9009. So on
this machine the guarded branch was unreachable, and what remained was the
unconditional fallback — the line about port 8090.

9009 is not wrong in general; it is what some Windows builds return. The
mistake was treating one build's code as the test for "command not found".

## The clue that was on screen and did not help

Line 13 is `cmd.exe` reporting the missing command in its own words:

```
'wget1' 不是內部或外部命令、可執行的程式或批次檔。
```

The information was never absent from the screen. But it is the shell's
message, not the program's, and it is **localized** — a reader searching the
log for `not recognized` finds nothing, and a reader scanning for `[Win]`
prefixes skips it. The fix's comment makes this point explicitly.

---

## After the fix

`d7_t3_log.txt`, same failure, lines 15–17:

```
[Win] Two things to check, in this order:
[Win]   1. Is wget installed? It is NOT a built-in Windows program -- curl is,
          since Win10 1803, but wget is not. Run "where wget". A missing command
          comes back as exit code 1 or 9009 depending on the Windows build, and
          cmd.exe prints its own (localized) "not recognized" line just above this one.
[Win]   2. Is the server's HTTP asset port 8090 reachable? http://192.168.1.107:8090/horse_scene.bin
```

Both checks now print for **every** nonzero exit code, in the order worth
trying, and the text names the localized line so a reader knows to look just
above. The fix's comment carries an instruction with it: do not narrow this
back down to one check, because the exit code for "command not found" is not
the same on every Windows build.

---

## The part that makes this worth printing

Everything else in T3w passed. With no scene loaded, the worker refused to
return an all-zero tile, disconnected so the Server could reassign the task,
and exited 1 having rendered 0 tiles — `t3w-case_log.txt` lines 20–30. The
failure handling was exactly as designed.

What failed was the diagnostics, and it failed in a specific way: **when the
download broke, the single message that fired pointed at the one part of the
path that was working.** A reader following it would have spent their time on
the firewall and the HTTP server.

The fix's own comment notes this had happened before — the same confusion
between `curl` and `wget`, recorded in an earlier note at the top of the same
function, and then this branch repeated it one layer down. A hint that only
fires on one exit code is a hint that usually does not fire.
