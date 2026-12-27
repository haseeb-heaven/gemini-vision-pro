/* ReUnix project code; BSD-style error reporting interface. */
#ifndef _TRUEUNIX_ERR_H
#define _TRUEUNIX_ERR_H

#ifdef __cplusplus
extern "C" {
#endif
void err(int eval, const char *format, ...);
void errx(int eval, const char *format, ...);
void warn(const char *format, ...);
void warnx(const char *format, ...);

#ifdef __cplusplus
}
#endif
#endif
