/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <locale.h>
#include <langinfo.h>
#include <ctype.h>
#include <time.h>

int main(void)
{
    char *loc;
    struct lconv *lc;
    struct tm t;
    char buffer[64];
    size_t n;

    loc = setlocale(LC_ALL, "C");
    CONF_CHECK(loc != NULL && strcmp(loc, "C") == 0, "setlocale(LC_ALL, C)");
    CONF_CHECK(setlocale(LC_ALL, "POSIX") != NULL, "setlocale(LC_ALL, POSIX)");
    CONF_CHECK(strcmp(setlocale(LC_ALL, NULL), "C") == 0,
               "POSIX locale reports canonical C");
    CONF_CHECK(setlocale(LC_ALL, "en_US.UTF-8") == NULL,
               "unsupported locale returns NULL");
    CONF_CHECK(strcmp(setlocale(LC_ALL, NULL), "C") == 0,
               "failed setlocale keeps current locale");
    CONF_CHECK(setlocale(LC_CTYPE, NULL) != NULL, "setlocale query LC_CTYPE");

    CONF_CHECK(strcmp(nl_langinfo(CODESET), "ANSI_X3.4-1968") == 0,
               "nl_langinfo CODESET");
    CONF_CHECK(strcmp(nl_langinfo(DAY_1), "Sunday") == 0, "nl_langinfo DAY_1");
    CONF_CHECK(strcmp(nl_langinfo(ABDAY_3), "Tue") == 0, "nl_langinfo ABDAY_3");
    CONF_CHECK(strcmp(nl_langinfo(MON_12), "December") == 0, "nl_langinfo MON_12");
    CONF_CHECK(strcmp(nl_langinfo(ABMON_12), "Dec") == 0, "nl_langinfo ABMON_12");
    CONF_CHECK(strcmp(nl_langinfo(RADIXCHAR), ".") == 0, "nl_langinfo RADIXCHAR");
    CONF_CHECK(strcmp(nl_langinfo(D_FMT), "%m/%d/%y") == 0, "nl_langinfo D_FMT");
    CONF_CHECK(strcmp(nl_langinfo(AM_STR), "AM") == 0, "nl_langinfo AM_STR");
    CONF_CHECK(strcmp(nl_langinfo(YESEXPR), "^[yY]") == 0, "nl_langinfo YESEXPR");

    lc = localeconv();
    CONF_CHECK(lc != NULL && strcmp(lc->decimal_point, ".") == 0,
               "localeconv decimal_point");
    CONF_CHECK(lc->thousands_sep != NULL && lc->thousands_sep[0] == '\0',
               "localeconv thousands_sep");
    CONF_CHECK(lc->frac_digits == 127, "localeconv C-locale frac_digits");

    CONF_CHECK(isalpha('A') && isalpha('z') && !isalpha('5'), "ctype isalpha");
    CONF_CHECK(isdigit('7') && !isdigit('x'), "ctype isdigit");
    CONF_CHECK(isxdigit('F') && isxdigit('9') && !isxdigit('g'), "ctype isxdigit");
    CONF_CHECK(isspace(' ') && isspace('\t') && !isspace('a'), "ctype isspace");
    CONF_CHECK(isblank(' ') && isblank('\t') && !isblank('\n'), "ctype isblank");
    CONF_CHECK(ispunct('!') && !ispunct('a'), "ctype ispunct");
    CONF_CHECK(isprint(' ') && !isprint('\n'), "ctype isprint");
    CONF_CHECK(isgraph('A') && !isgraph(' '), "ctype isgraph");
    CONF_CHECK(iscntrl('\n') && iscntrl(127) && !iscntrl('A'), "ctype iscntrl");
    CONF_CHECK(isupper('Q') && islower('q') && !isupper('q'), "ctype case classes");
    CONF_CHECK(toupper('a') == 'A' && tolower('Z') == 'z', "case conversion");
    CONF_CHECK(toupper('5') == '5' && tolower('5') == '5', "non-letters unchanged");
    CONF_CHECK(isalpha(EOF) == 0, "EOF is not alpha");

    memset(&t, 0, sizeof(t));
    t.tm_year = 124;
    t.tm_mon = 11;
    t.tm_mday = 25;
    t.tm_wday = 3;
    t.tm_hour = 10;
    n = strftime(buffer, sizeof(buffer), "%A %B %Y", &t);
    CONF_CHECK(n > 0 && strcmp(buffer, "Wednesday December 2024") == 0,
               "strftime uses locale names");
    return conf_finish();
}
