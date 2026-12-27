/* ReUnix project code; not part of original Research Unix V7. */
/*
 * POSIX locale support for the ReUnix C library. The C and POSIX locales are
 * real locale data records: character classification and case conversion are
 * built from the locale's class strings, and LC_NUMERIC / LC_TIME /
 * LC_MONETARY / LC_MESSAGES strings come from the same record.
 */

#include <errno.h>
#include <langinfo.h>
#include <limits.h>
#include <locale.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "reunix_l10n.h"

#define LC_COUNT 6

struct reunix_locale {
    const char *name;
    const char *codeset;
    const char *upper;
    const char *lower;
    const char *digit;
    const char *xdigit;
    const char *space;
    const char *blank;
    const char *punct;
    const char *decimal_point;
    const char *thousands_sep;
    const char *grouping;
    const char *int_curr_symbol;
    const char *currency_symbol;
    const char *mon_decimal_point;
    const char *mon_thousands_sep;
    const char *mon_grouping;
    const char *positive_sign;
    const char *negative_sign;
    char int_frac_digits;
    char frac_digits;
    char p_cs_precedes;
    char p_sep_by_space;
    char n_cs_precedes;
    char n_sep_by_space;
    char p_sign_posn;
    char n_sign_posn;
    char int_p_cs_precedes;
    char int_p_sep_by_space;
    char int_n_cs_precedes;
    char int_n_sep_by_space;
    char int_p_sign_posn;
    char int_n_sign_posn;
    const char *d_t_fmt;
    const char *d_fmt;
    const char *t_fmt;
    const char *t_fmt_ampm;
    const char *am_str;
    const char *pm_str;
    const char *day[7];
    const char *abday[7];
    const char *mon[12];
    const char *abmon[12];
    const char *yesexpr;
    const char *noexpr;
    const char *yesstr;
    const char *nostr;
    const char *crncystr;
};

static const struct reunix_locale reunix_locale_c = {
    "C",
    "ANSI_X3.4-1968",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
    "0123456789",
    "0123456789ABCDEFabcdef",
    " \t\n\v\f\r",
    " \t",
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    ".",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    "%a %b %e %H:%M:%S %Y",
    "%m/%d/%y",
    "%H:%M:%S",
    "%I:%M:%S %p",
    "AM",
    "PM",
    { "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" },
    { "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" },
    { "January", "February", "March", "April", "May", "June",
      "July", "August", "September", "October", "November", "December" },
    { "Jan", "Feb", "Mar", "Apr", "May", "Jun",
      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" },
    "^[yY]",
    "^[nN]",
    "yes",
    "no",
    ""
};

struct reunix_locale_entry {
    const char *name;
    const struct reunix_locale *data;
};

static const struct reunix_locale_entry reunix_locales[] = {
    { "C", &reunix_locale_c },
    { "POSIX", &reunix_locale_c }
};

#define LOCALE_COUNT ((int)(sizeof(reunix_locales) / sizeof(reunix_locales[0])))

static const struct reunix_locale *current_locale[LC_COUNT];
static char locale_name_buffer[64];
static struct lconv current_lconv;
static unsigned short ctype_bits[256];
static unsigned char case_upper[256];
static unsigned char case_lower[256];

static void ensure_initialised(void);

static const struct reunix_locale *find_locale(const char *name)
{
    int i;

    if (name == NULL)
        return NULL;
    for (i = 0; i < LOCALE_COUNT; i++)
        if (strcmp(name, reunix_locales[i].name) == 0)
            return reunix_locales[i].data;
    return NULL;
}

static void mark_class(const char *chars, unsigned short bits)
{
    const unsigned char *cursor = (const unsigned char *)chars;
    unsigned int ch;

    if (cursor == NULL)
        return;
    while (*cursor != '\0') {
        ch = *cursor++;
        if (ch < 256)
            ctype_bits[ch] |= bits;
    }
}

static void build_tables(const struct reunix_locale *loc)
{
    unsigned int ch;

    memset(ctype_bits, 0, sizeof(ctype_bits));
    for (ch = 0; ch < 256; ch++) {
        case_upper[ch] = (unsigned char)ch;
        case_lower[ch] = (unsigned char)ch;
    }
    mark_class(loc->upper, REUNIX_CT_UPPER | REUNIX_CT_ALPHA | REUNIX_CT_ALNUM |
                           REUNIX_CT_PRINT | REUNIX_CT_GRAPH);
    mark_class(loc->lower, REUNIX_CT_LOWER | REUNIX_CT_ALPHA | REUNIX_CT_ALNUM |
                           REUNIX_CT_PRINT | REUNIX_CT_GRAPH);
    mark_class(loc->digit, REUNIX_CT_DIGIT | REUNIX_CT_XDIGIT | REUNIX_CT_ALNUM |
                           REUNIX_CT_PRINT | REUNIX_CT_GRAPH);
    mark_class(loc->xdigit, REUNIX_CT_XDIGIT);
    mark_class(loc->space, REUNIX_CT_SPACE);
    mark_class(loc->blank, REUNIX_CT_BLANK | REUNIX_CT_SPACE);
    mark_class(loc->punct, REUNIX_CT_PUNCT | REUNIX_CT_PRINT | REUNIX_CT_GRAPH);
    for (ch = 0; ch < 32; ch++)
        ctype_bits[ch] |= REUNIX_CT_CNTRL;
    ctype_bits[127] |= REUNIX_CT_CNTRL;
    for (ch = 32; ch < 127; ch++) {
        ctype_bits[ch] |= REUNIX_CT_PRINT;
        if (ch != 32)
            ctype_bits[ch] |= REUNIX_CT_GRAPH;
    }
    for (ch = 0; ch < 256; ch++) {
        unsigned short bits = ctype_bits[ch];

        if ((bits & REUNIX_CT_UPPER) && (bits & REUNIX_CT_LOWER))
            continue;
        if (bits & REUNIX_CT_UPPER)
            case_lower[ch] = (unsigned char)(ch + ('a' - 'A'));
        if (bits & REUNIX_CT_LOWER)
            case_upper[ch] = (unsigned char)(ch - ('a' - 'A'));
    }
}

static void build_lconv(const struct reunix_locale *numeric,
                        const struct reunix_locale *monetary)
{
    memset(&current_lconv, 0, sizeof(current_lconv));
    current_lconv.decimal_point = (char *)numeric->decimal_point;
    current_lconv.thousands_sep = (char *)numeric->thousands_sep;
    current_lconv.grouping = (char *)numeric->grouping;
    current_lconv.int_curr_symbol = (char *)monetary->int_curr_symbol;
    current_lconv.currency_symbol = (char *)monetary->currency_symbol;
    current_lconv.mon_decimal_point = (char *)monetary->mon_decimal_point;
    current_lconv.mon_thousands_sep = (char *)monetary->mon_thousands_sep;
    current_lconv.mon_grouping = (char *)monetary->mon_grouping;
    current_lconv.positive_sign = (char *)monetary->positive_sign;
    current_lconv.negative_sign = (char *)monetary->negative_sign;
    current_lconv.int_frac_digits = monetary->int_frac_digits;
    current_lconv.frac_digits = monetary->frac_digits;
    current_lconv.p_cs_precedes = monetary->p_cs_precedes;
    current_lconv.p_sep_by_space = monetary->p_sep_by_space;
    current_lconv.n_cs_precedes = monetary->n_cs_precedes;
    current_lconv.n_sep_by_space = monetary->n_sep_by_space;
    current_lconv.p_sign_posn = monetary->p_sign_posn;
    current_lconv.n_sign_posn = monetary->n_sign_posn;
    current_lconv.int_p_cs_precedes = monetary->int_p_cs_precedes;
    current_lconv.int_p_sep_by_space = monetary->int_p_sep_by_space;
    current_lconv.int_n_cs_precedes = monetary->int_n_cs_precedes;
    current_lconv.int_n_sep_by_space = monetary->int_n_sep_by_space;
    current_lconv.int_p_sign_posn = monetary->int_p_sign_posn;
    current_lconv.int_n_sign_posn = monetary->int_n_sign_posn;
}

static const char *category_env(int category)
{
    switch (category) {
    case LC_COLLATE: return "LC_COLLATE";
    case LC_CTYPE: return "LC_CTYPE";
    case LC_MONETARY: return "LC_MONETARY";
    case LC_NUMERIC: return "LC_NUMERIC";
    case LC_TIME: return "LC_TIME";
    case LC_MESSAGES: return "LC_MESSAGES";
    default: return "LANG";
    }
}

static const struct reunix_locale *resolve_locale_name(int category,
                                                       const char *locale)
{
    const char *name = locale;
    const struct reunix_locale *found;

    if (locale[0] == '\0') {
        name = getenv("LC_ALL");
        if (name == NULL || name[0] == '\0')
            name = getenv(category_env(category));
        if ((name == NULL || name[0] == '\0') && category != LC_ALL)
            name = getenv("LANG");
        if (name == NULL || name[0] == '\0')
            name = "C";
    }
    found = find_locale(name);
    return found;
}

char *setlocale(int category, const char *locale)
{
    const struct reunix_locale *found;
    int first, last, i;

    ensure_initialised();
    if (category < LC_ALL || category > LC_MESSAGES)
        return NULL;
    if (locale == NULL) {
        if (category == LC_ALL) {
            for (i = 1; i < LC_COUNT; i++)
                if (current_locale[i] != current_locale[0])
                    break;
            if (i >= LC_COUNT) {
                strncpy(locale_name_buffer, current_locale[0]->name,
                        sizeof(locale_name_buffer) - 1);
                locale_name_buffer[sizeof(locale_name_buffer) - 1] = '\0';
                return locale_name_buffer;
            }
            locale_name_buffer[0] = '\0';
            return locale_name_buffer;
        }
        return (char *)current_locale[category - 1]->name;
    }
    found = resolve_locale_name(category, locale);
    if (found == NULL)
        return NULL;
    if (category == LC_ALL) {
        first = 1;
        last = LC_COUNT - 1;
    } else {
        first = category;
        last = category;
    }
    for (i = first; i <= last; i++)
        current_locale[i - 1] = found;
    build_tables(current_locale[LC_CTYPE - 1]);
    build_lconv(current_locale[LC_NUMERIC - 1], current_locale[LC_MONETARY - 1]);
    strncpy(locale_name_buffer, found->name, sizeof(locale_name_buffer) - 1);
    locale_name_buffer[sizeof(locale_name_buffer) - 1] = '\0';
    return locale_name_buffer;
}

struct lconv *localeconv(void)
{
    ensure_initialised();
    return &current_lconv;
}

char *nl_langinfo(int item)
{
    const struct reunix_locale *loc;
    const struct reunix_locale *numeric;
    const struct reunix_locale *time_loc;
    const struct reunix_locale *messages;

    ensure_initialised();
    loc = current_locale[LC_CTYPE - 1];
    numeric = current_locale[LC_NUMERIC - 1];
    time_loc = current_locale[LC_TIME - 1];
    messages = current_locale[LC_MESSAGES - 1];

    if (item == CODESET)
        return (char *)loc->codeset;
    if (item == D_T_FMT)
        return (char *)time_loc->d_t_fmt;
    if (item == D_FMT)
        return (char *)time_loc->d_fmt;
    if (item == T_FMT)
        return (char *)time_loc->t_fmt;
    if (item == T_FMT_AMPM)
        return (char *)time_loc->t_fmt_ampm;
    if (item == AM_STR)
        return (char *)time_loc->am_str;
    if (item == PM_STR)
        return (char *)time_loc->pm_str;
    if (item >= DAY_1 && item <= DAY_7)
        return (char *)time_loc->day[item - DAY_1];
    if (item >= ABDAY_1 && item <= ABDAY_7)
        return (char *)time_loc->abday[item - ABDAY_1];
    if (item >= MON_1 && item <= MON_12)
        return (char *)time_loc->mon[item - MON_1];
    if (item >= ABMON_1 && item <= ABMON_12)
        return (char *)time_loc->abmon[item - ABMON_1];
    if (item == RADIXCHAR)
        return (char *)numeric->decimal_point;
    if (item == THOUSEP)
        return (char *)numeric->thousands_sep;
    if (item == YESEXPR)
        return (char *)messages->yesexpr;
    if (item == NOEXPR)
        return (char *)messages->noexpr;
    if (item == CRNCYSTR)
        return (char *)current_locale[LC_MONETARY - 1]->crncystr;
    return "";
}

const unsigned short *reunix_ctype_table(void)
{
    ensure_initialised();
    return ctype_bits;
}

int reunix_ctype_test(int ch, unsigned short mask)
{
    ensure_initialised();
    if (ch < 0 || ch > 255)
        return 0;
    return (ctype_bits[ch] & mask) != 0;
}

int reunix_to_upper(int ch)
{
    ensure_initialised();
    if (ch < 0 || ch > 255)
        return ch;
    return case_upper[ch];
}

int reunix_to_lower(int ch)
{
    ensure_initialised();
    if (ch < 0 || ch > 255)
        return ch;
    return case_lower[ch];
}

/* Initialise the C locale at load time through the constructor list-free
 * path: the first locale call guarantees the tables are built. */
static void ensure_initialised(void)
{
    static int initialised = 0;

    if (!initialised) {
        int i;

        for (i = 0; i < LC_COUNT; i++)
            current_locale[i] = &reunix_locale_c;
        build_tables(&reunix_locale_c);
        build_lconv(&reunix_locale_c, &reunix_locale_c);
        strcpy(locale_name_buffer, "C");
        initialised = 1;
    }
}

int reunix_locale_ensure(void)
{
    ensure_initialised();
    return 0;
}
