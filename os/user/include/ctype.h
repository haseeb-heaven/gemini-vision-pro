/* ReUnix project code; not part of original Research Unix V7. */

#ifndef REUNIX_USER_CTYPE_H
#define REUNIX_USER_CTYPE_H

#ifdef __cplusplus
extern "C" {
#endif

int isspace(int ch);
int isdigit(int ch);
int isalpha(int ch);
int isalnum(int ch);
int isprint(int ch);
int isupper(int ch);
int islower(int ch);
int tolower(int ch);
int toupper(int ch);

int isblank(int ch);
int isxdigit(int ch);
int ispunct(int ch);
int iscntrl(int ch);
int isgraph(int ch);
int isascii(int ch);
int toascii(int ch);

#ifdef __cplusplus
}
#endif
#endif
