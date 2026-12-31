# -*- coding: utf-8 -*-
"""
D-8 (2026-12-13) -- MetalViewController.m only.

Fixes the finding from T8/T5w: the per-worker subtotal is keyed by worker id,
and a worker id is a CONNECTION, not a machine. Three Ctrl+C plus three
restarts made one Windows box print four rows with the same IP in them.

Also fixes the row order: enumerateKeysAndObjectsUsingBlock has no defined
order, which is why those four rows did not even come out in connection order.

Anchored, all-or-nothing, idempotent:
  * writes MetalViewController.m.bak first
  * if the marker is already present, nothing is done
  * if the anchor is not found exactly once, NOTHING is written

Usage:
    cd <directory that holds MetalViewController.m>
    python3 -I D8_apply.py
"""
import io, os, shutil, sys

PATH   = "MetalViewController.m"
MARKER = "D-8 (2026-12-13)"

OLD = """            // Per-worker subtotal
            [self.workerTaskCounts enumerateKeysAndObjectsUsingBlock:^(NSNumber *wid, NSNumber *tiles, BOOL *stop) {
                double wTime = [self.workerTaskTimes[wid] doubleValue];
                NSString *ip  = self.workerIPMap[wid] ?: @"Unknown";
                NSLog(NSLocalizedString(@"REPORT_WORKER_ROW", nil),
                      [ip UTF8String],
                      (long)[tiles integerValue],
                      wTime,
                      wTime / MAX(1, [tiles integerValue]));
            }];"""

NEW = """            // Per-worker subtotal, folded together BY MACHINE.
            //
            // D-8 (2026-12-13). workerTaskCounts is keyed by worker id, and a
            // worker id is a CONNECTION, not a machine. T5w interrupted the same
            // Windows box three times and restarted it each time, so one machine
            // arrived as four connections and this table printed FOUR rows that
            // all said 192.168.1.125 -- 2, 3, 3 and 13 tiles. Every number in
            // them was correct, the tile counts added up to 48, and the reader
            // still could not tell that the run had two machines in it, not five.
            //
            // Two separate things made it unreadable, and both are fixed here:
            //   1. one row per connection, with nothing on the row saying so;
            //   2. enumerateKeysAndObjectsUsingBlock has no defined enumeration
            //      order, so the four rows did not even come out in connection
            //      order -- there was no way to pair them back up by eye.
            // Sorting the worker ids first makes the order deterministic.
            //
            // Note what this does NOT do: it loses nothing. The per-tile detail
            // printed above still names every tile and who rendered it, and the
            // suffix below says how many connections a machine arrived on. The
            // machine count was available all along -- the server knows every
            // worker's IP -- and the report threw it away by keying the subtotal
            // on the connection id.
            NSArray *sortedWids =
                [self.workerTaskCounts.allKeys sortedArrayUsingSelector:@selector(compare:)];
            NSMutableArray      *ipOrder   = [NSMutableArray array];
            NSMutableDictionary *tilesByIP = [NSMutableDictionary dictionary];
            NSMutableDictionary *timeByIP  = [NSMutableDictionary dictionary];
            NSMutableDictionary *connsByIP = [NSMutableDictionary dictionary];
            for (NSNumber *wid in sortedWids) {
                NSString *ip = self.workerIPMap[wid] ?: @"Unknown";
                if (tilesByIP[ip] == nil) { [ipOrder addObject:ip]; }
                tilesByIP[ip] = @([tilesByIP[ip] integerValue]
                                  + [self.workerTaskCounts[wid] integerValue]);
                timeByIP[ip]  = @([timeByIP[ip] doubleValue]
                                  + [self.workerTaskTimes[wid] doubleValue]);
                connsByIP[ip] = @([connsByIP[ip] integerValue] + 1);
            }
            for (NSString *ip in ipOrder) {
                NSInteger tiles = [tilesByIP[ip] integerValue];
                double    wTime = [timeByIP[ip] doubleValue];
                NSInteger conns = [connsByIP[ip] integerValue];
                NSString *label = (conns > 1)
                    ? [NSString stringWithFormat:@"%@ (%ld conn)", ip, (long)conns]
                    : ip;
                NSLog(NSLocalizedString(@"REPORT_WORKER_ROW", nil),
                      [label UTF8String],
                      (long)tiles,
                      wTime,
                      wTime / MAX(1, tiles));
            }"""


def main():
    if not os.path.exists(PATH):
        sys.exit("NOT FOUND: %s -- run this from the directory that holds it." % PATH)
    src = io.open(PATH, encoding="utf-8", errors="surrogateescape").read()

    if MARKER in src:
        print("  SKIP      D-8 marker already present; nothing to do.")
        return

    n = src.count(OLD)
    if n != 1:
        sys.exit("ANCHOR MISS: the D-8 anchor was found %d times (need exactly 1).\n"
                 "Nothing was written. Send me the current MetalViewController.m\n"
                 "and I will re-cut the anchor." % n)

    shutil.copyfile(PATH, PATH + ".bak")
    io.open(PATH, "w", encoding="utf-8", errors="surrogateescape").write(src.replace(OLD, NEW, 1))
    print("  OK        D-8 applied (backup: %s.bak)" % PATH)
    print("  NEXT      run T5w again (Ctrl+C the Windows worker 2-3 times).")
    print("            Expect ONE row per machine, with '(N conn)' on any machine")
    print("            that reconnected, in connection order.")
    print("  WATCH     REPORT_WORKER_ROW pads the name field; '192.168.1.125 (4 conn)'")
    print("            is 22 characters, so it should still fit. If a column shifts,")
    print("            widen that field in the .strings file.")


if __name__ == "__main__":
    main()
