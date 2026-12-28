/* ReUnix project code; not part of original AT&T Unix. */
#include "../conf_test.h"
#include <time.h>

int main(void)
{
    time_t epoch = 0;
    struct tm *tm;
    char buf[64];
    struct tm copy;
    time_t back;

    tm = gmtime(&epoch);
    CONF_CHECK(tm != NULL, "gmtime epoch");
    if (tm != NULL) {
        CONF_CHECK(tm->tm_year == 70, "tm_year 70 for 1970");
        CONF_CHECK(tm->tm_mon == 0 && tm->tm_mday == 1, "Jan 1 1970");
        CONF_CHECK(tm->tm_hour == 0 && tm->tm_min == 0 && tm->tm_sec == 0,
                   "midnight UTC");
        CONF_CHECK(tm->tm_wday == 4, "1970-01-01 was Thursday");
        copy = *tm;
        memset(buf, 0, sizeof(buf));
        CONF_CHECK(strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &copy) > 0 &&
                   strcmp(buf, "1970-01-01 00:00:00") == 0,
                   "strftime formats epoch");
        CONF_CHECK(strftime(buf, sizeof(buf), "%j", &copy) > 0 &&
                   strcmp(buf, "001") == 0, "strftime day of year");
        back = timegm(&copy);
        CONF_CHECK(back == 0, "timegm roundtrip to epoch");
    }
    memset(&copy, 0, sizeof(copy));
    copy.tm_year = 100;
    copy.tm_mon = 11;
    copy.tm_mday = 31;
    copy.tm_hour = 23;
    copy.tm_min = 59;
    copy.tm_sec = 59;
    CONF_CHECK(mktime(&copy) > 0, "mktime produces positive time");
    CONF_CHECK(difftime(100, 40) == 60.0, "difftime difference");
    return conf_finish();
}
