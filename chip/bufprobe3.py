"""Raw view (oob 3) with a scalar offset LARGER than the records (TRANSLATOR-2, 15 Dec; 339d476c takes soffset 0xd6b7f7e1 on 0x4000 records).
The reference model: from + size > records.saturating_sub(soffset) -> out. If the chip wraps records - soffset instead, these
reads are in bounds and give the pattern at base + soffset + offset (inside the allocation here, so no fault either way).
Only positive offsets that stay inside the 8 KiB allocation are tried: a negative one could reach unmapped memory."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bufprobe as b  # noqa: E402  (allocates the pattern buffer, does not run its own cases)

print("device:", b.gpu.name, "base", hex(b.BASE))
b.show("raw, soffset 512 > records 256", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in (0, 4, 8)], records=256, oob=3, soffset=512)
b.show("raw, soffset 300 > records 256", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in (0, 4)], records=256, oob=3, soffset=300)
b.show("raw, soffset 256 = records", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in (0, 4)], records=256, oob=3, soffset=256)
b.show("control: raw, soffset 252 < records", "buffer_load_dword v4, v3, s[4:7], s8 offen", [(0, o) for o in (0, 4)], records=256, oob=3, soffset=252)
b.show("raw, inst offset 512 > records", "buffer_load_dword v4, v3, s[4:7], 0 offen offset:512", [(0, o) for o in (0, 4)], records=256, oob=3)
