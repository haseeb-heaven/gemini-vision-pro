/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <locale.h>
#include <langinfo.h>

int main(void)
{
    struct lconv *lc;
    char *codeset;

    CONF_CHECK(setlocale(LC_ALL, "C") != NULL, "setlocale C");
    lc = localeconv();
    CONF_CHECK(lc != NULL, "localeconv non-null");
    if (lc != NULL) {
        CONF_CHECK(lc->decimal_point != NULL && strcmp(lc->decimal_point, ".") == 0,
                   "C decimal point is .");
        CONF_CHECK(lc->thousands_sep != NULL && strcmp(lc->thousands_sep, "") == 0,
                   "C thousands separator empty");
        CONF_CHECK(lc->currency_symbol != NULL, "currency_symbol non-null");
        CONF_CHECK(lc->int_curr_symbol != NULL, "int_curr_symbol non-null");
    }
    codeset = nl_langinfo(CODESET);
    CONF_CHECK(codeset != NULL && codeset[0] != '\0', "nl_langinfo CODESET non-empty");
    CONF_CHECK(nl_langinfo(DAY_1) != NULL && strcmp(nl_langinfo(DAY_1), "Sunday") == 0,
               "DAY_1 is Sunday in C");
    CONF_CHECK(nl_langinfo(MON_12) != NULL && strcmp(nl_langinfo(MON_12), "December") == 0,
               "MON_12 is December in C");
    CONF_CHECK(nl_langinfo(RADIXCHAR) != NULL && strcmp(nl_langinfo(RADIXCHAR), ".") == 0,
               "RADIXCHAR is .");
    CONF_CHECK(nl_langinfo(YESEXPR) != NULL && nl_langinfo(YESEXPR)[0] != '\0',
               "YESEXPR non-empty");
    return conf_finish();
}
