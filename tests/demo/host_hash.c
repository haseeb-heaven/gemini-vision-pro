/* ReUnix project code; host-side helper for the decisive demo.
 * Prints the expected FNV-1a checksum of the 4096-byte guest pattern file
 * (byte i = i % 251) so the runner can verify the guest-computed value. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    int size = (argc > 1) ? atoi(argv[1]) : 4096;
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < size; i++) {
        h ^= (uint8_t)(i % 251);
        h *= 16777619u;
    }
    printf("size=%d fnv=%d\n", size, (int32_t)h);
    return 0;
}
