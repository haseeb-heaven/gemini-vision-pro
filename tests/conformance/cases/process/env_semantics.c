/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <stdlib.h>

int main(void)
{
    CONF_CHECK(setenv("CF_ENV", "one", 0) == 0, "setenv new");
    CONF_CHECK(strcmp(getenv("CF_ENV"), "one") == 0, "getenv reads new");
    CONF_CHECK(setenv("CF_ENV", "two", 0) == 0, "setenv no overwrite");
    CONF_CHECK(strcmp(getenv("CF_ENV"), "one") == 0, "no overwrite preserved");
    CONF_CHECK(setenv("CF_ENV", "two", 1) == 0, "setenv overwrite");
    CONF_CHECK(strcmp(getenv("CF_ENV"), "two") == 0, "overwrite applied");
    CONF_CHECK(unsetenv("CF_ENV") == 0, "unsetenv");
    CONF_CHECK(getenv("CF_ENV") == NULL, "unsetenv removed");
    errno = 0;
    CONF_CHECK(setenv("BAD=NAME", "x", 1) == -1 && errno == EINVAL,
               "setenv name with '=' -> EINVAL");
    errno = 0;
    CONF_CHECK(setenv("", "x", 1) == -1 && errno == EINVAL,
               "setenv empty name -> EINVAL");
    return conf_finish();
}
