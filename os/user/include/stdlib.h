/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_STDLIB_H
#define REUNIX_USER_STDLIB_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#define alloca(size) __builtin_alloca(size)

void *malloc(size_t size);
void *calloc(size_t count, size_t size);
void *realloc(void *pointer, size_t size);
void free(void *pointer);
void exit(int status) __attribute__((noreturn));
void qsort(void *base, size_t count, size_t element_size,
           int (*compare)(const void *, const void *));
int atoi(const char *string);
char *getenv(const char *name);
int setenv(const char *name, const char *value, int overwrite);
int unsetenv(const char *name);
int putenv(char *string);
int posix_openpt(int oflag);
int grantpt(int fildes);
int unlockpt(int fildes);
char *ptsname(int fildes);


long strtol(const char *text, char **end, int base);
unsigned long strtoul(const char *text, char **end, int base);
int abs(int value);
long labs(long value);
void abort(void) __attribute__((noreturn));
long atol(const char *text);
double strtod(const char *text, char **end_pointer);
double atof(const char *text);
void *bsearch(const void *key, const void *base, size_t count, size_t size, int (*compare)(const void *, const void *));
long long strtoll(const char *text, char **end, int base);
unsigned long long strtoull(const char *text, char **end, int base);
int system(const char *command);
int posix_memalign(void **pointer, size_t alignment, size_t size);
void *memalign(size_t alignment, size_t size);
void *aligned_alloc(size_t alignment, size_t size);
int atexit(void (*function)(void));
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#define RAND_MAX 2147483647
#define MB_CUR_MAX 4
char *realpath(const char *path, char *resolved);
int mkstemp(char *tmpl);
typedef struct { int quot; int rem; } div_t;
typedef struct { long quot; long rem; } ldiv_t;
typedef struct { long long quot; long long rem; } lldiv_t;
div_t div(int x, int y);
ldiv_t ldiv(long x, long y);
lldiv_t lldiv(long long x, long long y);
int rand(void);
long random(void);
void srandom(unsigned int seed);
char *initstate(unsigned int seed, char *state, size_t n);
char *setstate(const char *state);
void srand(unsigned int seed);
long lrand48(void);
void srand48(long seed);

#ifdef __cplusplus
}
#endif
#endif
