#!/usr/bin/env python3
"""Generate dbghelp_fwd.def forwarding all exports of System32\\dbghelp.dll."""

import os
import struct
import sys

SYSTEM_ROOT = os.environ.get("SystemRoot", r"C:\Windows")
SYSTEM32_DBGHELP = os.path.join(SYSTEM_ROOT, "System32", "dbghelp.dll")
# shortcut: PE export forwarders cannot expand %SystemRoot%; assumes C:\Windows.
FORWARD_PREFIX = r"C:\Windows\System32\dbghelp"


def rva_to_offset(rva, sections):
    for vaddr, vsize, rptr, rsize in sections:
        if vaddr <= rva < vaddr + max(vsize, rsize):
            return rptr + (rva - vaddr)
    raise ValueError(f"RVA 0x{rva:x} not in any PE section")


def read_cstr(data, offset):
    end = data.find(b"\x00", offset)
    if end == -1:
        raise ValueError(f"Unterminated string at 0x{offset:x}")
    return data[offset:end].decode("ascii")


def parse_exports(path):
    with open(path, "rb") as f:
        data = f.read()

    if data[:2] != b"MZ":
        raise ValueError("Not a PE file (missing MZ)")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        raise ValueError("Not a PE file (missing PE signature)")

    num_sections = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    opt_size = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    opt_off = e_lfanew + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic != 0x20B:  # PE32+
        raise ValueError(f"Expected PE32+ (0x20b), got 0x{magic:x}")

    export_rva, export_size = struct.unpack_from("<II", data, opt_off + 112)
    if export_rva == 0 or export_size == 0:
        raise ValueError("No export directory")

    sec_off = opt_off + opt_size
    sections = []
    for i in range(num_sections):
        off = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vaddr, vsize, rptr, rsize))

    exp_off = rva_to_offset(export_rva, sections)
    (
        _flags,
        _ts,
        _maj,
        _min,
        _name_rva,
        ordinal_base,
        num_funcs,
        num_names,
        funcs_rva,
        names_rva,
        ords_rva,
    ) = struct.unpack_from("<IIHHIIIIIII", data, exp_off)

    funcs_off = rva_to_offset(funcs_rva, sections)
    names_off = rva_to_offset(names_rva, sections)
    ords_off = rva_to_offset(ords_rva, sections)

    ord_to_name = {}
    for i in range(num_names):
        name_rva = struct.unpack_from("<I", data, names_off + i * 4)[0]
        ord_idx = struct.unpack_from("<H", data, ords_off + i * 2)[0]
        ord_to_name[ord_idx] = read_cstr(data, rva_to_offset(name_rva, sections))

    exports = []
    for i in range(num_funcs):
        func_rva = struct.unpack_from("<I", data, funcs_off + i * 4)[0]
        if func_rva == 0:
            continue
        ordinal = ordinal_base + i
        name = ord_to_name.get(i)
        exports.append((ordinal, name))

    return exports


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "dist", "dbghelp_fwd.def"
    )
    src_dll = sys.argv[2] if len(sys.argv) > 2 else SYSTEM32_DBGHELP
    exports = parse_exports(src_dll)

    lines = ["LIBRARY dbghelp", "EXPORTS"]
    for ordinal, name in exports:
        if name:
            lines.append(f'    {name}="{FORWARD_PREFIX}.{name}" @{ordinal}')
        else:
            lines.append(f'    ord_{ordinal}="{FORWARD_PREFIX}.#{ordinal}" @{ordinal} NONAME')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Generated {out_path} with {len(exports)} forwarded exports")


if __name__ == "__main__":
    main()
