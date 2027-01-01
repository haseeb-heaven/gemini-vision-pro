/* ReUnix project code; not part of original Research Unix V7. */

#include <ctype.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
extern int errno;
#define V7_ENOMEM 12
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <v7_sys.h>
#include "reunix_l10n.h"

extern char _end[];

static char *current_break = NULL;

void *
v7_sbrk(int32_t increment)
{
    char *previous;
    char *target;

    if (current_break == NULL) {
        current_break = _end;
    }

    previous = current_break;
    if (increment == 0) {
        return previous;
    }

    target = previous + increment;
    if (v7_brk(target) < 0) {
        return (void *)-1;
    }

    current_break = target;
    return previous;
}

#ifndef ENOMEM
#define ENOMEM 12
#endif
#ifndef EINVAL
#define EINVAL 22
#endif

#define ALLOC_ALIGN(value) (((value) + 15U) & ~(size_t)15U)
#define ALLOC_MIN_CHUNK (64U * 1024U)

#ifdef REUNIX_SVR4
void *v7_s4_heap_map(uint32_t length);

/* UnixWare 1.0 caps the guest at 64 MiB with no swap area: brk() and
   /dev/zero mappings share a small anonymous budget that also has to cover
   process stacks.  Serve every heap chunk from a file-backed MAP_SHARED
   mapping instead, so the VM can page heap pages to disk and leave the
   anonymous budget for stacks and other mappings. */
static void *
heap_grow(size_t *bytes)
{
    size_t aligned;
    void *memory;

    aligned = (*bytes + 65535U) & ~65535U;
    if (aligned < 65536U)
        aligned = 65536U;
    memory = v7_s4_heap_map((uint32_t)aligned);
    if (memory != NULL) {
        *bytes = aligned;
    } else {
        static const char oom_msg[] = "REUNIX_OOM heap_grow failed\n";
        v7_write(2, oom_msg, sizeof(oom_msg) - 1U);
    }
    return memory;
}
#else
static void *
heap_grow(size_t *bytes)
{
    return v7_sbrk((int32_t)*bytes);
}
#endif

typedef struct alloc_block {
    size_t size;
    size_t prev_size;
    struct alloc_block *next;
    struct alloc_block *prev;
} alloc_block;

#define ALLOC_HEADER_SIZE ALLOC_ALIGN(sizeof(alloc_block))
#define ALLOC_INUSE 1U
#define ALLOC_MIN_BLOCK ALLOC_ALIGN(ALLOC_HEADER_SIZE + 8U)
#define ALLOC_SMALL_LIMIT 1024U
#define ALLOC_BINS 192U

#define ALLOC_ALIGNED_TAG ((size_t)0xa1160000U)
#define BLOCK_SIZE(block) ((block)->size & ~(size_t)ALLOC_INUSE)
#define BLOCK_USED(block) (((block)->size & ALLOC_INUSE) != 0)

static alloc_block *alloc_bins[ALLOC_BINS];
__attribute__((weak)) int v7_thread_preempt_disabled = 0;

static unsigned int
alloc_bin_index(size_t block_size)
{
    unsigned int index;
    size_t scaled;

    if (block_size <= ALLOC_SMALL_LIMIT) {
        return (unsigned int)(block_size >> 3);
    }
    index = ALLOC_SMALL_LIMIT >> 3;
    scaled = block_size >> 10;
    while (scaled > 1U && index + 1U < ALLOC_BINS) {
        scaled >>= 1;
        index++;
    }
    return index;
}

static void
alloc_bin_insert(alloc_block *block)
{
    unsigned int index = alloc_bin_index(BLOCK_SIZE(block));
    block->prev = NULL;
    block->next = alloc_bins[index];
    if (alloc_bins[index] != NULL) {
        alloc_bins[index]->prev = block;
    }
    alloc_bins[index] = block;
}

static void
alloc_bin_remove(alloc_block *block)
{
    unsigned int index = alloc_bin_index(BLOCK_SIZE(block));
    if (block->prev != NULL) {
        block->prev->next = block->next;
    } else {
        alloc_bins[index] = block->next;
    }
    if (block->next != NULL) {
        block->next->prev = block->prev;
    }
    block->next = NULL;
    block->prev = NULL;
}

static alloc_block *
alloc_new_chunk(size_t need)
{
    size_t want;
    void *memory;
    char *base;
    alloc_block *block;
    alloc_block *sentinel;
    size_t block_total;

    want = need < ALLOC_MIN_CHUNK ? ALLOC_MIN_CHUNK : ALLOC_ALIGN(need);
    want = ALLOC_ALIGN(want + ALLOC_HEADER_SIZE);
    memory = heap_grow(&want);
    if (memory == NULL || memory == (void *)-1) {
#ifdef REUNIX_SVR4
        errno = V7_ENOMEM;
#endif
        return NULL;
    }
    base = (char *)(((uintptr_t)memory + 15U) & ~(uintptr_t)15U);
    if ((size_t)(base - (char *)memory) + ALLOC_HEADER_SIZE >= want) {
        return NULL;
    }
    block_total = want - (size_t)(base - (char *)memory) - ALLOC_HEADER_SIZE;
    block = (alloc_block *)base;
    block->size = block_total;
    block->prev_size = 0;
    block->next = NULL;
    block->prev = NULL;
    sentinel = (alloc_block *)(base + block_total);
    sentinel->size = ALLOC_HEADER_SIZE | ALLOC_INUSE;
    sentinel->prev_size = block_total;
    sentinel->next = NULL;
    sentinel->prev = NULL;
    return block;
}

static alloc_block *
alloc_split(alloc_block *block, size_t need)
{
    size_t total = BLOCK_SIZE(block);

    if (total >= need + ALLOC_MIN_BLOCK) {
        alloc_block *remainder = (alloc_block *)((char *)block + need);
        alloc_block *after;
        size_t rest = total - need;

        remainder->size = rest;
        remainder->prev_size = need;
        remainder->next = NULL;
        remainder->prev = NULL;
        after = (alloc_block *)((char *)remainder + rest);
        after->prev_size = rest;
        alloc_bin_insert(remainder);
        block->size = need | ALLOC_INUSE;
    } else {
        block->size = total | ALLOC_INUSE;
    }
    return block;
}

void *
malloc(size_t size)
{
    size_t need;
    alloc_block *block;
    unsigned int index;

    v7_thread_preempt_disabled++;
    if (size > (size_t)-1 - ALLOC_HEADER_SIZE - 8U) {
        v7_thread_preempt_disabled--;
        return NULL;
    }
    need = ALLOC_ALIGN(size + ALLOC_HEADER_SIZE);
    if (need < ALLOC_MIN_BLOCK) {
        need = ALLOC_MIN_BLOCK;
    }

    for (index = alloc_bin_index(need); index < ALLOC_BINS; index++) {
        for (block = alloc_bins[index]; block != NULL; block = block->next) {
            if (BLOCK_SIZE(block) >= need) {
                alloc_bin_remove(block);
                alloc_split(block, need);
                v7_thread_preempt_disabled--;
                return (char *)block + ALLOC_HEADER_SIZE;
            }
        }
    }

    block = alloc_new_chunk(need);
    if (block == NULL) {
        v7_thread_preempt_disabled--;
        return NULL;
    }
    alloc_split(block, need);
    v7_thread_preempt_disabled--;
    return (char *)block + ALLOC_HEADER_SIZE;
}

void *
calloc(size_t count, size_t size)
{
    size_t total = count * size;
    void *pointer;
    if (size != 0 && total / size != count) {
        return NULL;
    }
    pointer = malloc(total);
    if (pointer != NULL) {
        memset(pointer, 0, total);
    }
    return pointer;
}

void free(void *pointer)
{
    alloc_block *block;
    alloc_block *next;
    alloc_block *prev;

    v7_thread_preempt_disabled++;
    if (pointer == NULL) {
        v7_thread_preempt_disabled--;
        return;
    }
    block = (alloc_block *)((char *)pointer - ALLOC_HEADER_SIZE);
    if (BLOCK_SIZE(block) == ALLOC_ALIGNED_TAG) {
        free(block->prev);
        v7_thread_preempt_disabled--;
        return;
    }
    next = (alloc_block *)((char *)block + BLOCK_SIZE(block));
    if (!BLOCK_USED(next)) {
        alloc_bin_remove(next);
        block->size = BLOCK_SIZE(block) + BLOCK_SIZE(next);
    }
    if (block->prev_size != 0) {
        prev = (alloc_block *)((char *)block - block->prev_size);
        if (!BLOCK_USED(prev)) {
            alloc_bin_remove(prev);
            prev->size = BLOCK_SIZE(prev) + BLOCK_SIZE(block);
            block = prev;
        }
    }
    block->size = BLOCK_SIZE(block);
    next = (alloc_block *)((char *)block + BLOCK_SIZE(block));
    next->prev_size = BLOCK_SIZE(block);
    alloc_bin_insert(block);
    v7_thread_preempt_disabled--;
}

void *
realloc(void *pointer, size_t size)
{
    alloc_block *block;
    void *updated;
    size_t capacity;
    size_t copy_bytes;

    v7_thread_preempt_disabled++;
    if (pointer == NULL) {
        v7_thread_preempt_disabled--;
        return malloc(size);
    }
    if (size == 0) {
        v7_thread_preempt_disabled--;
        free(pointer);
        return NULL;
    }
    block = (alloc_block *)((char *)pointer - ALLOC_HEADER_SIZE);
    capacity = BLOCK_SIZE(block) - ALLOC_HEADER_SIZE;
    if (capacity >= size) {
        v7_thread_preempt_disabled--;
        return pointer;
    }
    updated = malloc(size);
    if (updated == NULL) {
        v7_thread_preempt_disabled--;
        return NULL;
    }
    copy_bytes = capacity < size ? capacity : size;
    memcpy(updated, pointer, copy_bytes);
    free(pointer);
    v7_thread_preempt_disabled--;
    return updated;
}

int v7_posix_memalign(void **pointer, size_t alignment, size_t size)
{
    void *raw;
    uintptr_t aligned;
    alloc_block *shim;

    if (pointer == NULL || alignment == 0U ||
        (alignment & (alignment - 1U)) != 0U ||
        alignment % sizeof(void *) != 0U) {
        return EINVAL;
    }
    if (alignment <= 16U) {
        void *block = malloc(size);
        if (block == NULL) {
            return ENOMEM;
        }
        *pointer = block;
        return 0;
    }
    if (size > (size_t)-1 - alignment - ALLOC_HEADER_SIZE) {
        return ENOMEM;
    }
    raw = malloc(size + alignment + ALLOC_HEADER_SIZE);
    if (raw == NULL) {
        return ENOMEM;
    }
    aligned = ((uintptr_t)raw + ALLOC_HEADER_SIZE + alignment - 1U) &
        ~(uintptr_t)(alignment - 1U);
    shim = (alloc_block *)(aligned - ALLOC_HEADER_SIZE);
    shim->size = ALLOC_ALIGNED_TAG | ALLOC_INUSE;
    shim->prev_size = 0;
    shim->next = NULL;
    shim->prev = (alloc_block *)raw;
    *pointer = (void *)aligned;
    return 0;
}

void exit(int status)
{
    v7_exit(status);
}

int atoi(const char *string)
{
    int sign = 1;
    int value = 0;

    if (string == NULL) {
        return 0;
    }
    while (isspace((unsigned char)*string)) {
        string++;
    }
    if (*string == '-') {
        sign = -1;
        string++;
    } else if (*string == '+') {
        string++;
    }
    while (isdigit((unsigned char)*string)) {
        value = value * 10 + (*string - '0');
        string++;
    }
    return value * sign;
}

static void swap_bytes(char *left, char *right, size_t size)
{
    while (size-- > 0) {
        char tmp = *left;
        *left++ = *right;
        *right++ = tmp;
    }
}

void qsort(void *base, size_t count, size_t element_size,
      int (*compare)(const void *, const void *))
{
    char *bytes = (char *)base;
    size_t i;
    size_t j;

    if (base == NULL || count < 2 || element_size == 0 || compare == NULL) {
        return;
    }

    for (i = 0; i < count - 1; i++) {
        for (j = i + 1; j < count; j++) {
            char *left = bytes + i * element_size;
            char *right = bytes + j * element_size;
            if (compare(left, right) > 0) {
                swap_bytes(left, right, element_size);
            }
        }
    }
}

void *
memcpy(void *destination, const void *source, size_t count)
{
    uint8_t *dst = (uint8_t *)destination;
    const uint8_t *src = (const uint8_t *)source;
    while (count-- > 0) {
        *dst++ = *src++;
    }
    return destination;
}

void *
memmove(void *destination, const void *source, size_t count)
{
    uint8_t *dst = (uint8_t *)destination;
    const uint8_t *src = (const uint8_t *)source;
    if (dst == src || count == 0) {
        return destination;
    }
    if (dst < src) {
        while (count-- > 0) {
            *dst++ = *src++;
        }
    } else {
        dst += count;
        src += count;
        while (count-- > 0) {
            *--dst = *--src;
        }
    }
    return destination;
}

void *
memset(void *destination, int value, size_t count)
{
    uint8_t *dst = (uint8_t *)destination;
    while (count-- > 0) {
        *dst++ = (uint8_t)value;
    }
    return destination;
}

int memcmp(const void *left, const void *right, size_t count)
{
    const uint8_t *a = (const uint8_t *)left;
    const uint8_t *b = (const uint8_t *)right;
    while (count-- > 0) {
        if (*a != *b) {
            return (int)*a - (int)*b;
        }
        a++;
        b++;
    }
    return 0;
}

size_t strlen(const char *string)
{
    size_t len = 0;
    while (string[len] != '\0') {
        len++;
    }
    return len;
}

size_t strnlen(const char *string, size_t max_len)
{
    size_t len = 0;
    while (len < max_len && string[len] != '\0') {
        len++;
    }
    return len;
}

int strcmp(const char *left, const char *right)
{
    while (*left != '\0' && *left == *right) {
        left++;
        right++;
    }
    return (int)(unsigned char)*left - (int)(unsigned char)*right;
}

int strncmp(const char *left, const char *right, size_t count)
{
    while (count-- > 0) {
        if (*left != *right || *left == '\0') {
            return (int)(unsigned char)*left - (int)(unsigned char)*right;
        }
        left++;
        right++;
    }
    return 0;
}

char *
strcpy(char *destination, const char *source)
{
    char *out = destination;
    while ((*out++ = *source++) != '\0') {
    }
    return destination;
}

char *
strncpy(char *destination, const char *source, size_t count)
{
    char *out = destination;
    while (count > 0 && *source != '\0') {
        *out++ = *source++;
        count--;
    }
    while (count-- > 0) {
        *out++ = '\0';
    }
    return destination;
}

char *
strcat(char *destination, const char *source)
{
    char *out = destination + strlen(destination);
    strcpy(out, source);
    return destination;
}

char *
strncat(char *destination, const char *source, size_t count)
{
    char *out = destination + strlen(destination);
    while (count-- > 0 && *source != '\0') {
        *out++ = *source++;
    }
    *out = '\0';
    return destination;
}

char *
strchr(const char *string, int ch)
{
    char target = (char)ch;
    while (*string != '\0') {
        if (*string == target) {
            return (char *)string;
        }
        string++;
    }
    return target == '\0' ? (char *)string : NULL;
}

char *
strrchr(const char *string, int ch)
{
    char target = (char)ch;
    const char *match = NULL;
    while (*string != '\0') {
        if (*string == target) {
            match = string;
        }
        string++;
    }
    return target == '\0' ? (char *)string : (char *)match;
}

char *
strstr(const char *haystack, const char *needle)
{
    size_t needle_len = strlen(needle);
    if (needle_len == 0) {
        return (char *)haystack;
    }
    while (*haystack != '\0') {
        if (*haystack == *needle && strncmp(haystack, needle, needle_len) == 0) {
            return (char *)haystack;
        }
        haystack++;
    }
    return NULL;
}

int isspace(int ch) { return reunix_ctype_test(ch, REUNIX_CT_SPACE); }
int isdigit(int ch) { return reunix_ctype_test(ch, REUNIX_CT_DIGIT); }
int isupper(int ch) { return reunix_ctype_test(ch, REUNIX_CT_UPPER); }
int islower(int ch) { return reunix_ctype_test(ch, REUNIX_CT_LOWER); }
int isalpha(int ch) { return reunix_ctype_test(ch, REUNIX_CT_ALPHA); }
int isalnum(int ch) { return reunix_ctype_test(ch, REUNIX_CT_ALNUM); }
int isprint(int ch) { return reunix_ctype_test(ch, REUNIX_CT_PRINT); }
int tolower(int ch) { return reunix_to_lower(ch); }
int toupper(int ch) { return reunix_to_upper(ch); }

static void format_emit_char(char *buffer, size_t capacity, size_t *written, char ch)
{
    if (capacity > 0 && *written + 1 < capacity) {
        buffer[*written] = ch;
    }
    (*written)++;
}

static uint64_t udivmod_u64(uint64_t dividend, uint32_t divisor, uint32_t *remainder_out)
{
    uint64_t quotient = 0;
    uint64_t rem = 0;

    if (dividend <= UINT32_MAX) {
        uint32_t d32 = (uint32_t)dividend;
        if (remainder_out != NULL) {
            *remainder_out = d32 % divisor;
        }
        return (uint64_t)(d32 / divisor);
    }

    for (int bit = 63; bit >= 0; bit--) {
        rem = (rem << 1) | ((dividend >> bit) & 1ULL);
        if (rem >= divisor) {
            rem -= divisor;
            quotient |= (1ULL << bit);
        }
    }
    if (remainder_out != NULL) {
        *remainder_out = (uint32_t)rem;
    }
    return quotient;
}

static void format_emit_unsigned(char *buffer, size_t capacity, size_t *written,
                     uint64_t value, unsigned int base, bool uppercase,
                     int width, char pad_char)
{
    static const char lower_digits[] = "0123456789abcdef";
    static const char upper_digits[] = "0123456789ABCDEF";
    const char *digits = uppercase ? upper_digits : lower_digits;
    char temp[32];
    int count = 0;

    if (value == 0) {
        temp[count++] = '0';
    } else {
        while (value > 0 && count < (int)sizeof(temp)) {
            uint32_t rem = 0;
            value = udivmod_u64(value, base, &rem);
            temp[count++] = digits[rem];
        }
    }

    while (width > count) {
        format_emit_char(buffer, capacity, written, pad_char);
        width--;
    }
    while (count > 0) {
        format_emit_char(buffer, capacity, written, temp[--count]);
    }
}

int vsnprintf(char *buffer, size_t capacity, const char *format, va_list args)
{
    size_t written = 0;

    while (*format != '\0') {
        char pad_char = ' ';
        int width = 0;
        int left_align = 0;
        int is_long = 0;
        int is_long_long = 0;

        if (*format != '%') {
            format_emit_char(buffer, capacity, &written, *format++);
            continue;
        }
        format++;

        if (*format == '%') {
            format_emit_char(buffer, capacity, &written, *format++);
            continue;
        }

        if (*format == '-') {
            left_align = 1;
            format++;
        }
        if (*format == '0') {
            pad_char = '0';
            format++;
        }
        while (isdigit((unsigned char)*format)) {
            width = width * 10 + (*format - '0');
            format++;
        }
        while (*format == 'l') {
            if (is_long) {
                is_long_long = 1;
            }
            is_long = 1;
            format++;
        }
        if (*format == 'z') {
            is_long = 1;
            format++;
        }

        switch (*format) {
        case 'c': {
            char ch = (char)va_arg(args, int);
            format_emit_char(buffer, capacity, &written, ch);
            while (--width > 0) {
                format_emit_char(buffer, capacity, &written, ' ');
            }
            break;
        }
        case 's': {
            const char *str = va_arg(args, const char *);
            int len;
            if (str == NULL) {
                str = "(null)";
            }
            len = (int)strlen(str);
            if (!left_align) {
                while (width > len) {
                    format_emit_char(buffer, capacity, &written, ' ');
                    width--;
                }
            }
            while (*str != '\0') {
                format_emit_char(buffer, capacity, &written, *str++);
            }
            if (left_align) {
                while (width > len) {
                    format_emit_char(buffer, capacity, &written, ' ');
                    width--;
                }
            }
            break;
        }
        case 'd':
        case 'i': {
            int64_t val = is_long_long ? va_arg(args, int64_t)
                        : is_long      ? (int64_t)va_arg(args, long)
                                       : (int64_t)va_arg(args, int);
            uint64_t mag;
            if (val < 0) {
                format_emit_char(buffer, capacity, &written, '-');
                mag = (uint64_t)(-val);
                if (width > 0) {
                    width--;
                }
            } else {
                mag = (uint64_t)val;
            }
            format_emit_unsigned(buffer, capacity, &written, mag, 10, false, width, pad_char);
            break;
        }
        case 'u': {
            uint64_t val = is_long_long ? va_arg(args, uint64_t)
                         : is_long      ? (uint64_t)va_arg(args, unsigned long)
                                        : (uint64_t)va_arg(args, unsigned int);
            format_emit_unsigned(buffer, capacity, &written, val, 10, false, width, pad_char);
            break;
        }
        case 'o': {
            uint64_t val = is_long_long ? va_arg(args, uint64_t)
                         : is_long      ? (uint64_t)va_arg(args, unsigned long)
                                        : (uint64_t)va_arg(args, unsigned int);
            format_emit_unsigned(buffer, capacity, &written, val, 8, false,
                                 width, pad_char);
            break;
        }
        case 'x':
        case 'X': {
            uint64_t val = is_long_long ? va_arg(args, uint64_t)
                         : is_long      ? (uint64_t)va_arg(args, unsigned long)
                                        : (uint64_t)va_arg(args, unsigned int);
            format_emit_unsigned(buffer, capacity, &written, val, 16, (*format == 'X'),
                                 width, pad_char);
            break;
        }
        case 'p': {
            uintptr_t ptr = (uintptr_t)va_arg(args, void *);
            format_emit_char(buffer, capacity, &written, '0');
            format_emit_char(buffer, capacity, &written, 'x');
            format_emit_unsigned(buffer, capacity, &written, (uint64_t)ptr, 16, false, 8, '0');
            break;
        }
        default:
            format_emit_char(buffer, capacity, &written, *format);
            break;
        }
        if (*format != '\0') {
            format++;
        }
    }

    if (capacity > 0) {
        size_t nul_index = written < capacity ? written : capacity - 1;
        buffer[nul_index] = '\0';
    }
    return (int)written;
}

int snprintf(char *buffer, size_t capacity, const char *format, ...)
{
    va_list args;
    int result;
    va_start(args, format);
    result = vsnprintf(buffer, capacity, format, args);
    va_end(args);
    return result;
}

static FILE stdin_file = {0, 0, 0, -1};
static FILE stdout_file = {1, 0, 0, -1};
static FILE stderr_file = {2, 0, 0, -1};
FILE *stdin = &stdin_file;
FILE *stdout = &stdout_file;
FILE *stderr = &stderr_file;

int fprintf(FILE *stream, const char *format, ...)
{
    char buffer[512];
    va_list args;
    int len;
    if (stream == NULL || stream->fd < 0) {
        return -1;
    }
    va_start(args, format);
    len = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    if (len > 0) {
        size_t out_len = (size_t)len < sizeof(buffer) ? (size_t)len : sizeof(buffer) - 1;
        v7_write(stream->fd, buffer, out_len);
    }
    return len;
}

FILE *
fopen(const char *path, const char *mode)
{
    int fd;
    FILE *file;
    if (path == NULL || mode == NULL) {
        return NULL;
    }
    if (mode[0] == 'w') {
        fd = v7_creat(path, 0644);
    } else if (mode[0] == 'r') {
        fd = v7_open(path, V7_O_RDONLY);
    } else {
        return NULL;
    }
    if (fd < 0) {
        return NULL;
    }
    file = (FILE *)malloc(sizeof(FILE));
    if (file == NULL) {
        v7_close(fd);
        return NULL;
    }
    file->fd = fd;
    file->error = 0;
    file->eof = 0;
    file->unget = -1;
    return file;
}

int printf(const char *format, ...)
{
    char buffer[1024];
    va_list args;
    int len;
    va_start(args, format);
    len = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    if (len > 0) {
        size_t out_len = (size_t)len < sizeof(buffer) ? (size_t)len : sizeof(buffer) - 1U;
        v7_write(1, buffer, out_len);
    }
    return len;
}

size_t fread(void *ptr, size_t size, size_t count, FILE *stream)
{
    size_t total = size * count;
    size_t done = 0;
    uint8_t *out = (uint8_t *)ptr;
    if (stream == NULL || stream->fd < 0 || total == 0) {
        return 0;
    }
    while (done < total) {
        int n = v7_read(stream->fd, out + done, total - done);
        if (n < 0) {
            stream->error = 1;
            break;
        }
        if (n == 0) {
            stream->eof = 1;
            break;
        }
        done += (size_t)n;
    }
    return done / size;
}

int fgetc(FILE *stream)
{
    uint8_t byte = 0;
    int n;
    if (stream == NULL || stream->fd < 0) {
        return EOF;
    }
    if (stream->unget >= 0) {
        int pushed = stream->unget;
        stream->unget = -1;
        stream->eof = 0;
        return pushed;
    }
    n = v7_read(stream->fd, &byte, 1);
    if (n < 0) {
        stream->error = 1;
        return EOF;
    }
    if (n == 0) {
        stream->eof = 1;
        return EOF;
    }
    return (int)byte;
}

int getchar(void)
{
    return fgetc(stdin);
}

int ungetc(int ch, FILE *stream)
{
    if (stream == NULL || ch == EOF) {
        return EOF;
    }
    stream->unget = (int)(unsigned char)ch;
    stream->eof = 0;
    return ch;
}

char *fgets(char *buf, int size, FILE *stream)
{
    int idx = 0;
    if (buf == NULL || size <= 0 || stream == NULL) {
        return NULL;
    }
    while (idx + 1 < size) {
        int c = fgetc(stream);
        if (c == EOF) {
            break;
        }
        buf[idx++] = (char)c;
        if (c == '\n') {
            break;
        }
    }
    if (idx == 0) {
        return NULL;
    }
    buf[idx] = '\0';
    return buf;
}

size_t fwrite(const void *ptr, size_t size, size_t count, FILE *stream)
{
    size_t total = size * count;
    int written;
    if (stream == NULL || stream->fd < 0 || total == 0) {
        return 0;
    }
    written = v7_write(stream->fd, ptr, total);
    if (written < 0) {
        stream->error = 1;
        return 0;
    }
    return (size_t)written / size;
}

int fputc(int ch, FILE *stream)
{
    uint8_t byte = (uint8_t)ch;
    if (stream == NULL || stream->fd < 0) {
        return EOF;
    }
    if (v7_write(stream->fd, &byte, 1) != 1) {
        stream->error = 1;
        return EOF;
    }
    return (int)byte;
}

int putchar(int ch)
{
    return fputc(ch, stdout);
}

int fputs(const char *s, FILE *stream)
{
    size_t len;
    if (s == NULL || stream == NULL) {
        return EOF;
    }
    len = strlen(s);
    if (len == 0) {
        return 0;
    }
    return fwrite(s, 1, len, stream) == len ? 0 : EOF;
}

int puts(const char *s)
{
    if (fputs(s, stdout) == EOF) {
        return EOF;
    }
    return fputc('\n', stdout) == EOF ? EOF : 0;
}

int ferror(FILE *stream)
{
    return stream != NULL ? stream->error : 1;
}

int feof(FILE *stream)
{
    return stream != NULL ? stream->eof : 1;
}

int fclose(FILE *stream)
{
    int fd;
    if (stream == NULL) {
        return -1;
    }
    fd = stream->fd;
    if (stream != &stdin_file && stream != &stdout_file && stream != &stderr_file) {
        free(stream);
    }
    return v7_close(fd);
}

int fseek(FILE *stream, long offset, int whence)
{
    if (stream == NULL || stream->fd < 0) {
        return -1;
    }
    if (v7_lseek(stream->fd, (int32_t)offset, whence) < 0) {
        return -1;
    }
    stream->eof = 0;
    stream->error = 0;
    return 0;
}

long ftell(FILE *stream)
{
    if (stream == NULL || stream->fd < 0) {
        return -1;
    }
    return (long)v7_lseek(stream->fd, 0, 1);
}

char *getenv(const char *name)
{
    size_t len;

    if (name == NULL || environ == NULL) {
        return NULL;
    }
    len = strlen(name);
    for (int i = 0; environ[i] != NULL; i++) {
        if (strncmp(environ[i], name, len) == 0 && environ[i][len] == '=') {
            return environ[i] + len + 1;
        }
    }
    return NULL;
}

/* Output is written straight to the descriptor, so there is nothing to flush. */
int fflush(FILE *stream)
{
    (void)stream;
    return 0;
}

int vfprintf(FILE *stream, const char *format, va_list args)
{
    char buffer[1024];
    int len = vsnprintf(buffer, sizeof(buffer), format, args);
    if (len > 0 && stream != NULL && stream->fd >= 0) {
        size_t out_len = (size_t)len < sizeof(buffer) ? (size_t)len : sizeof(buffer) - 1U;
        v7_write(stream->fd, buffer, out_len);
    }
    return len;
}

int vprintf(const char *format, va_list args)
{
    return vfprintf(stdout, format, args);
}

void rewind(FILE *stream)
{
    if (stream == NULL)
        return;
    (void)fseek(stream, 0L, SEEK_SET);
    stream->eof = 0;
    stream->error = 0;
    stream->unget = -1;
}

int mkstemp(char *tmpl)
{
    static unsigned int counter = 0;
    size_t len;
    size_t pos;

    if (tmpl == NULL)
        return -1;
    len = strlen(tmpl);
    pos = len;
    while (pos > 0 && tmpl[pos - 1U] == 'X')
        pos--;
    if (len - pos < 6U)
        return -1;
    for (size_t idx = 0; idx < 1000U; idx++) {
        int fd;
        char suffix[7];
        size_t n = (size_t)snprintf(suffix, sizeof(suffix), "%06u", counter % 1000000U);
        counter++;
        if (n != 6U)
            return -1;
        memcpy(tmpl + len - 6U, suffix, 6U);
        fd = v7_open(tmpl, 2);
        if (fd < 0) {
            fd = v7_creat(tmpl, 0600);
            if (fd >= 0) {
                v7_close(fd);
                fd = v7_open(tmpl, 2);
            }
        }
        if (fd >= 0)
            return fd;
    }
    return -1;
}

FILE *tmpfile(void)
{
    char template[80];
    int fd;
    FILE *file;
    const char *dir = getenv("TMPDIR");

    if (dir == NULL || dir[0] == '\0')
        dir = "/tmp"; /* NOSONAR: POSIX tmpfile() falls back to /tmp and uses mkstemp() */
    if (snprintf(template, sizeof(template), "%s/reunix-tmpXXXXXX", dir) >= (int)sizeof(template))
        return NULL;
    fd = mkstemp(template);
    if (fd < 0)
        return NULL;
    v7_unlink(template);
    file = (FILE *)malloc(sizeof(FILE));
    if (file == NULL) {
        v7_close(fd);
        return NULL;
    }
    file->fd = fd;
    file->error = 0;
    file->eof = 0;
    file->unget = -1;
    return file;
}

div_t div(int x, int y)
{
    div_t r;
    r.quot = x / y;
    r.rem = x % y;
    return r;
}

ldiv_t ldiv(long x, long y)
{
    ldiv_t r;
    r.quot = x / y;
    r.rem = x % y;
    return r;
}

char *initstate(unsigned int seed, char *state, size_t n)
{
    (void)seed;
    (void)n;
    return state;
}

char *setstate(const char *state)
{
    return (char *)state;
}
