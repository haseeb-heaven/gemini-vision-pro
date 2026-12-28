/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <ctype.h>
#include <locale.h>

int main(void)
{
    int i;
    CONF_CHECK(setlocale(LC_ALL, "C") != NULL, "setlocale C");
    CONF_CHECK(setlocale(LC_ALL, NULL) != NULL, "setlocale query");
    CONF_CHECK(setlocale(LC_CTYPE, "POSIX") != NULL, "setlocale POSIX accepted");
    CONF_CHECK(isalpha('a') && isalpha('Z') && !isalpha('1'), "isalpha");
    CONF_CHECK(isdigit('5') && !isdigit('x') && !isdigit(EOF), "isdigit");
    CONF_CHECK(isalnum('9') && isalnum('q') && !isalnum('!'), "isalnum");
    CONF_CHECK(isspace(' ') && isspace('\n') && !isspace('x'), "isspace");
    CONF_CHECK(isupper('A') && !isupper('a'), "isupper");
    CONF_CHECK(islower('a') && !islower('A'), "islower");
    CONF_CHECK(isxdigit('f') && isxdigit('0') && !isxdigit('g'), "isxdigit");
    CONF_CHECK(ispunct(';') && !ispunct('a'), "ispunct");
    CONF_CHECK(iscntrl('\n') && !iscntrl('a'), "iscntrl");
    CONF_CHECK(isprint(' ') && isprint('~') && !isprint('\n'), "isprint");
    CONF_CHECK(isgraph('!') && !isgraph(' '), "isgraph");
    CONF_CHECK(tolower('A') == 'a' && toupper('z') == 'Z', "tolower/toupper");
    for (i = 0; i < 127; i++) {
        if (isalpha(i) != ((i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z')))
            break;
    }
    CONF_CHECK(i == 127, "isalpha matches C locale for ASCII");
    return conf_finish();
}
