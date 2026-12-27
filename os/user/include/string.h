/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_STRING_H
#define REUNIX_USER_STRING_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>

void *memcpy(void *destination, const void *source, size_t count);
void *memmove(void *destination, const void *source, size_t count);
void *memset(void *destination, int value, size_t count);
int memcmp(const void *left, const void *right, size_t count);
void *memchr(const void *memory, int character, size_t count);

size_t strlen(const char *string);
size_t strnlen(const char *string, size_t max_len);
int strcmp(const char *left, const char *right);
int strncmp(const char *left, const char *right, size_t count);
char *strcpy(char *destination, const char *source);
char *strncpy(char *destination, const char *source, size_t count);
char *strcat(char *destination, const char *source);
char *strncat(char *destination, const char *source, size_t count);
char *strchr(const char *string, int ch);
char *strrchr(const char *string, int ch);
char *strstr(const char *haystack, const char *needle);


char *strdup(const char *text);
const char *strerror(int error_number);
size_t strspn(const char *text, const char *accept);
size_t strcspn(const char *text, const char *reject);
char *strpbrk(const char *text, const char *accept);
int strcoll(const char *left, const char *right);
size_t strxfrm(char *destination, const char *source, size_t count);
char *strtok(char *text, const char *delimiters);
char *strtok_r(char *text, const char *delimiters, char **state);
char *strsignal(int signal_number);
char *strerror_r(int error_number, char *buffer, size_t length);
int strcasecmp(const char *left, const char *right);
int strncasecmp(const char *left, const char *right, size_t count);

#ifdef __cplusplus
}
#endif
#endif
