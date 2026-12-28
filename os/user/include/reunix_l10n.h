/* ReUnix project code; not part of original Research Unix V7. */
#ifndef REUNIX_L10N_H
#define REUNIX_L10N_H

#define REUNIX_CT_UPPER  0x0001u
#define REUNIX_CT_LOWER  0x0002u
#define REUNIX_CT_ALPHA  0x0004u
#define REUNIX_CT_DIGIT  0x0008u
#define REUNIX_CT_XDIGIT 0x0010u
#define REUNIX_CT_SPACE  0x0020u
#define REUNIX_CT_BLANK  0x0040u
#define REUNIX_CT_PRINT  0x0080u
#define REUNIX_CT_GRAPH  0x0100u
#define REUNIX_CT_CNTRL  0x0200u
#define REUNIX_CT_PUNCT  0x0400u
#define REUNIX_CT_ALNUM  0x0800u

const unsigned short *reunix_ctype_table(void);
int reunix_ctype_test(int ch, unsigned short mask);
int reunix_to_upper(int ch);
int reunix_to_lower(int ch);

#endif
