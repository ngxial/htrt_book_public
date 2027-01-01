# -*- coding: utf-8 -*-
"""
D-7 (2026-12-13) -- cornell_win.cu only.

Fixes the finding from T8/T3w: the `ret == 9009` branch never fires on Ray's
machine, so a missing wget printed only "check that port 8090 is reachable",
and port 8090 was fine.

Anchored, all-or-nothing, idempotent:
  * writes cornell_win.cu.bak first
  * if the marker is already present, nothing is done
  * if the anchor is not found exactly once, NOTHING is written

Usage:
    cd <directory that holds cornell_win.cu>
    python3 -I D7_apply.py
"""
import io, os, shutil, sys

PATH   = "cornell_win.cu"
MARKER = "D-7 (2026-12-13)"

OLD = """        std::cerr << "[Win] Download FAILED (wget exit code=" << ret << ")" << std::endl;
        if (ret == 9009) {
            std::cerr << "[Win] 9009 means the command was not found. wget is NOT a built-in"
                      << " Windows program; put wget.exe on PATH, or run from the directory"
                      << " that contains it." << std::endl;
        }
        std::cerr << "[Win] Also check that the server's HTTP port 8090 is reachable: "
                  << url << std::endl;
        return;"""

NEW = """        //
        // D-7 (2026-12-13). The 9009 branch that used to sit below was the only
        // place that said "wget may not be installed", and T3w proved it never
        // fires here. system() runs the command through cmd.exe /c, and when
        // cmd.exe cannot find the command it reports the error ITSELF and exits
        // 1, not 9009. So a missing wget printed "exit code=1" and then nothing
        // but "check that port 8090 is reachable" -- and port 8090 was fine.
        //
        // That is the A-9 mistake one layer down: the single message that fires
        // when the download breaks pointed at the part that was working. See the
        // A-9 note at the top of this function; it says exactly this about the
        // curl/wget mixup, and then this branch did it again.
        //
        // cmd.exe does print its own "'wget' is not recognized" line directly
        // above ours, so the information is on screen. But it is localized, so a
        // reader grepping the log in English will not find it, and it is not our
        // message, so it is easy to scroll past.
        //
        // Both checks are printed now, for every nonzero code, in the order
        // worth trying. Do not narrow this back down to one of them: the exit
        // code for "command not found" is not the same on every Windows build.
        std::cerr << "[Win] Download FAILED (wget exit code=" << ret << ")" << std::endl;
        std::cerr << "[Win] Two things to check, in this order:" << std::endl;
        std::cerr << "[Win]   1. Is wget installed? It is NOT a built-in Windows"
                  << " program -- curl is, since Win10 1803, but wget is not."
                  << " Run \\"where wget\\". A missing command comes back as exit"
                  << " code 1 or 9009 depending on the Windows build, and cmd.exe"
                  << " prints its own (localized) \\"not recognized\\" line just"
                  << " above this one." << std::endl;
        std::cerr << "[Win]   2. Is the server's HTTP asset port 8090 reachable?"
                  << " " << url << std::endl;
        return;"""


def main():
    if not os.path.exists(PATH):
        sys.exit("NOT FOUND: %s -- run this from the directory that holds it." % PATH)
    src = io.open(PATH, encoding="utf-8", errors="surrogateescape").read()

    if MARKER in src:
        print("  SKIP      D-7 marker already present; nothing to do.")
        return

    n = src.count(OLD)
    if n != 1:
        sys.exit("ANCHOR MISS: the D-7 anchor was found %d times (need exactly 1).\n"
                 "Nothing was written. Send me the current cornell_win.cu and I\n"
                 "will re-cut the anchor." % n)

    shutil.copyfile(PATH, PATH + ".bak")
    io.open(PATH, "w", encoding="utf-8", errors="surrogateescape").write(src.replace(OLD, NEW, 1))
    print("  OK        D-7 applied (backup: %s.bak)" % PATH)
    print("  NEXT      rebuild in RELEASE, then run T3w again (command -> wget1).")
    print("            Expect both numbered lines, not just the port-8090 one.")


if __name__ == "__main__":
    main()
