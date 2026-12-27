/* ReUnix project code; not part of original Research Unix V7.
 * Host-side deterministic adversarial fuzzer for the SVR4 local IPC socket
 * table (src/svr4/svr4_ipc.c) from issue #574. */

#include "reunix/svr4_ipc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ITERATIONS 200000U

static uint32_t rng_state = 0x49504331U;

static uint32_t rng_next(void)
{
    uint32_t x = rng_state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static int rng_range(int n)
{
    return (int)(rng_next() % (uint32_t)n);
}

int main(void)
{
    reunix_ipc_table *tbl;
    uint8_t payload[256];
    uint8_t out[256];
    char paths[8][REUNIX_IPC_PATH_MAX];
    uint32_t iter;
    unsigned int ops = 0;
    unsigned int sent = 0;
    unsigned int got = 0;

    tbl = (reunix_ipc_table *)calloc(1, sizeof(*tbl));
    if (tbl == NULL)
        return 1;
    reunix_ipc_init(tbl);
    for (int i = 0; i < 8; i++) {
        int n = 1 + rng_range(20);

        for (int j = 0; j < n; j++)
            paths[i][j] = (char)('a' + rng_range(26));
        paths[i][n] = '\0';
    }

    for (iter = 0; iter < FUZZ_ITERATIONS; iter++) {
        int fd = rng_range(REUNIX_IPC_MAX_SOCKETS + 4) - 2;
        int op = rng_range(10);

        ops++;
        switch (op) {
        case 0:
            (void)reunix_ipc_socket(tbl);
            break;
        case 1:
            (void)reunix_ipc_bind(tbl, fd,
                rng_range(8) == 0 ? NULL : paths[rng_range(8)]);
            break;
        case 2:
            (void)reunix_ipc_listen(tbl, fd, rng_range(20) - 2);
            break;
        case 3:
            (void)reunix_ipc_connect(tbl, fd,
                rng_range(8) == 0 ? NULL : paths[rng_range(8)]);
            break;
        case 4:
            (void)reunix_ipc_accept(tbl, fd);
            break;
        case 5: {
            int len = rng_range((int)sizeof(payload));

            if (reunix_ipc_send(tbl, fd, payload, (size_t)len) > 0)
                sent++;
            break;
        }
        case 6: {
            int len = rng_range((int)sizeof(out));
            int r = reunix_ipc_recv(tbl, fd, out, (size_t)len);

            if (r > 0)
                got++;
            break;
        }
        case 7:
            (void)reunix_ipc_close(tbl, fd);
            break;
        case 8:
            (void)reunix_ipc_send(tbl, fd, NULL, (size_t)rng_range(100));
            break;
        default:
            (void)reunix_ipc_recv(tbl, fd, NULL, (size_t)rng_range(100));
            break;
        }
    }
    printf("SVR4 IPC FUZZ PASS iterations=%u ops=%u sent=%u got=%u\n",
        FUZZ_ITERATIONS, ops, sent, got);
    free(tbl);
    return 0;
}
