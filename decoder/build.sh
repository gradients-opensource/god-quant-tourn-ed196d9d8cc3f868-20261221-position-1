set -e
gcc -O3 -shared -fPIC -o /build/q.so /decoder/q.c /decoder/bf16_ans.c
gcc -O3 -shared -fPIC -o /build/cells.so /decoder/cells.c -lm
gcc -O3 -shared -fPIC -o /build/q4.so /decoder/q4.c
