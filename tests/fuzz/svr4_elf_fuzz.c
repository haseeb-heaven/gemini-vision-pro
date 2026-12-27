/* ReUnix project code; not part of original Research Unix V7.
 * Host-side deterministic adversarial fuzzer for the SVR4 ELF32 parser
 * (src/svr4/svr4_elf.c) from issue #574. */

#include "reunix/svr4_elf.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ITERATIONS 200000U
#define IMAGE_MAX 4096U

static uint32_t rng_state = 0x454c4632U;

static uint32_t rng_next(void)
{
    uint32_t x = rng_state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static uint32_t rng_range(uint32_t n)
{
    return n == 0 ? 0 : rng_next() % n;
}

static void put_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)(v >> 8);
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

int main(void)
{
    uint8_t image[IMAGE_MAX];
    reunix_elf32_plan plan;
    uint32_t iter;
    unsigned int ok = 0;
    unsigned int err = 0;

    for (iter = 0; iter < FUZZ_ITERATIONS; iter++) {
        uint32_t len;
        uint32_t mode = rng_range(4);

        if (mode == 0) {
            len = rng_range(IMAGE_MAX + 1);
            for (uint32_t i = 0; i < len; i++)
                image[i] = (uint8_t)rng_next();
        } else {
            uint32_t phoff = 52;
            uint32_t phnum = (uint32_t)(1 + rng_range(20));
            uint32_t phentsize = 32;
            uint32_t total = phoff + phnum * phentsize;

            if (total > IMAGE_MAX)
                total = IMAGE_MAX;
            len = total + rng_range(64);
            if (len > IMAGE_MAX)
                len = IMAGE_MAX;
            for (uint32_t i = 0; i < len; i++)
                image[i] = (uint8_t)rng_next();
            image[0] = 0x7f;
            image[1] = 'E';
            image[2] = 'L';
            image[3] = 'F';
            image[4] = 1;
            image[5] = 1;
            image[6] = 1;
            put_le16(image + 16, (uint16_t)(rng_range(3) == 0 ? 2 : 3));
            put_le16(image + 18, 3);
            put_le32(image + 20, 1);
            put_le32(image + 24, rng_next());
            put_le32(image + 28, mode == 1 ? rng_next() : phoff);
            put_le16(image + 42, (uint16_t)(mode == 2 ? rng_next() :
                phentsize));
            put_le16(image + 44, (uint16_t)(mode == 2 ? rng_next() : phnum));
            if (total <= len) {
                for (uint32_t i = 0; i < phnum && phoff + i * 32 + 32 <= len;
                     i++) {
                    uint8_t *ph = image + phoff + i * 32;
                    uint32_t ptype;

                    if (i == 0 || rng_range(2))
                        ptype = 1U + rng_range(3);
                    else
                        ptype = rng_next();
                    if (i == 0)
                        ptype = 1U;
                    put_le32(ph + 0, ptype);
                    put_le32(ph + 4, rng_next());
                    put_le32(ph + 8, rng_next());
                    put_le32(ph + 12, rng_next());
                    {
                        uint32_t filesz = rng_range(2000);
                        uint32_t memsz = rng_range(2) ? rng_next() :
                            filesz + rng_range(64);

                        if (i == 0 && rng_range(2))
                            filesz = 0;
                        put_le32(ph + 16, filesz);
                        put_le32(ph + 20, memsz);
                        if (i == 0 && rng_range(2)) {
                            put_le32(ph + 4, 0);
                            put_le32(ph + 8, 0);
                            put_le32(ph + 16, 64);
                            put_le32(ph + 20, 64);
                        }
                    }
                    put_le32(ph + 24, rng_next());
                    put_le32(ph + 28, 0);
                }
            }
        }
        if (reunix_elf32_parse(image, len, &plan) == REUNIX_ELF_OK)
            ok++;
        else
            err++;
        if (reunix_elf32_parse(image, len, NULL) == REUNIX_ELF_OK) {
            fprintf(stderr, "svr4_elf_fuzz: NULL plan accepted\n");
            return 1;
        }
        (void)reunix_elf32_parse(NULL, len, &plan);
    }
    printf("SVR4 ELF FUZZ PASS iterations=%u parsed=%u rejected=%u\n",
        FUZZ_ITERATIONS, ok, err);
    return 0;
}
