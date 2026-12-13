Reference MikkTSpace C implementation by Morten S. Mikkelsen. Upstream:
https://github.com/mmikk/MikkTSpace. Original license notices are retained in the
C/header files. These sources were already used by this repository's local
`eval/lib/normal_frames.py` wrapper; they are now tracked for reproducible builds.

Build with `bash third_party/mikktspace/build.sh`. Generated libraries are ignored.
No legacy accumulated-tangent fallback is allowed in strict inherited-UV export.
