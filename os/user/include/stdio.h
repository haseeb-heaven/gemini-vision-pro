/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_STDIO_H
#define REUNIX_USER_STDIO_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdarg.h>
#include <stddef.h>

#define EOF (-1)

typedef struct v7_file {
    int fd;
    int error;
    int eof;
    int unget;
} FILE;

extern FILE *stdin;
extern FILE *stdout;
extern FILE *stderr;

int vsnprintf(char *buffer, size_t capacity, const char *format, va_list args);
int vprintf(const char *format, va_list args);
int snprintf(char *buffer, size_t capacity, const char *format, ...);
int printf(const char *format, ...);
int fprintf(FILE *stream, const char *format, ...);

FILE *fopen(const char *path, const char *mode);
FILE *popen(const char *command, const char *type);
int pclose(FILE *stream);
size_t fread(void *ptr, size_t size, size_t count, FILE *stream);
size_t fwrite(const void *ptr, size_t size, size_t count, FILE *stream);
int fgetc(FILE *stream);
int getchar(void);
char *fgets(char *buf, int size, FILE *stream);
int fputc(int ch, FILE *stream);
int putchar(int ch);
#define putc(ch, stream) fputc((ch), (stream))
int fputs(const char *s, FILE *stream);
int puts(const char *s);
int ferror(FILE *stream);
int fflush(FILE *stream);
int feof(FILE *stream);
int fclose(FILE *stream);


int sprintf(char *buffer, const char *format, ...);
int sscanf(const char *text, const char *format, ...);
int vsscanf(const char *text, const char *format, va_list args);
int vsprintf(char *buffer, const char *format, va_list args);

#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#define BUFSIZ 512
int fseek(FILE *stream, long offset, int whence);
void rewind(FILE *stream);
FILE *tmpfile(void);
long ftell(FILE *stream);
int rename(const char *oldpath, const char *newpath);
void perror(const char *prefix);
int fileno(FILE *stream);
int remove(const char *path);
FILE *fdopen(int fd, const char *mode);
int fseeko(FILE *stream, long offset, int whence);
long ftello(FILE *stream);
int getc(FILE *stream);
int ungetc(int ch, FILE *stream);
int fputc(int ch, FILE *stream);
int setvbuf(FILE *stream, char *buffer, int mode, size_t size);
void setbuf(FILE *stream, char *buffer);
#define _IOFBF 0
#define _IOLBF 1
#define _IONBF 2
#define FILENAME_MAX 256
FILE *freopen(const char *path, const char *mode, FILE *stream);
int fscanf(FILE *stream, const char *format, ...);
void clearerr(FILE *stream);
int vfprintf(FILE *stream, const char *format, va_list args);

#ifdef __cplusplus
}
#endif
#endif
