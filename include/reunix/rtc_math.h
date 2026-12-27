/* ReUnix project code; not part of original Research Unix V7.
 * Shared CMOS RTC register decoding, calendar validation, UTC epoch, and
 * configurable timezone conversion helpers (pure C11, freestanding-safe). */

#ifndef REUNIX_RTC_MATH_H
#define REUNIX_RTC_MATH_H

struct reunix_calendar_time {
    int year;
    int month;   /* 1..12 */
    int day;     /* 1..31 */
    int weekday; /* 0=Sun..6=Sat */
    int hour;    /* 0..23 */
    int minute;  /* 0..59 */
    int second;  /* 0..59 */
};

static inline int
reunix_is_leap_year(int year)
{
    return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
}

static inline int
reunix_days_in_month(int year, int month)
{
    static const int dm[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) {
        return 0;
    }
    if (month == 2 && reunix_is_leap_year(year)) {
        return 29;
    }
    return dm[month - 1];
}

static inline int
reunix_rtc_decode_bcd(unsigned char val)
{
    int hi = (val >> 4) & 0x0f;
    int lo = val & 0x0f;
    if (hi > 9 || lo > 9) {
        return -1;
    }
    return hi * 10 + lo;
}

static inline int
reunix_rtc_validate_and_to_epoch(int year, int month, int day, int hour, int minute, int second,
                                 unsigned int *out_epoch)
{
    unsigned int days = 0U;

    if (year < 1970 || year > 2099 || month < 1 || month > 12) {
        return 0;
    }
    if (day < 1 || day > reunix_days_in_month(year, month)) {
        return 0;
    }
    if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 59) {
        return 0;
    }

    for (int y = 1970; y < year; y++) {
        days += reunix_is_leap_year(y) ? 366U : 365U;
    }
    for (int m = 1; m < month; m++) {
        days += (unsigned int)reunix_days_in_month(year, m);
    }
    days += (unsigned int)(day - 1);

    if (out_epoch != 0) {
        *out_epoch = days * 86400U + (unsigned int)hour * 3600U + (unsigned int)minute * 60U +
                     (unsigned int)second;
    }
    return 1;
}

static inline int
reunix_rtc_decode_registers(unsigned char reg_sec, unsigned char reg_min, unsigned char reg_hour,
                            unsigned char reg_day, unsigned char reg_month, unsigned char reg_year,
                            unsigned char reg_century, unsigned char status_b,
                            unsigned int *out_epoch)
{
    int is_binary = (status_b & 0x04U) != 0U;
    int is_24h = (status_b & 0x02U) != 0U;
    int pm = (reg_hour & 0x80U) != 0U;
    unsigned char hour_raw = (unsigned char)(reg_hour & 0x7fU);
    int sec, min, hour, day, month, year, cent;

    if (is_binary) {
        sec = (int)reg_sec;
        min = (int)reg_min;
        hour = (int)hour_raw;
        day = (int)reg_day;
        month = (int)reg_month;
        year = (int)reg_year;
        cent = (int)reg_century;
    } else {
        sec = reunix_rtc_decode_bcd(reg_sec);
        min = reunix_rtc_decode_bcd(reg_min);
        hour = reunix_rtc_decode_bcd(hour_raw);
        day = reunix_rtc_decode_bcd(reg_day);
        month = reunix_rtc_decode_bcd(reg_month);
        year = reunix_rtc_decode_bcd(reg_year);
        cent = reunix_rtc_decode_bcd(reg_century);
    }

    if (sec < 0 || min < 0 || hour < 0 || day < 0 || month < 0 || year < 0) {
        return 0;
    }

    if (!is_24h) {
        if (hour < 1 || hour > 12) {
            return 0;
        }
        if (hour == 12) {
            hour = pm ? 12 : 0;
        } else if (pm) {
            hour += 12;
        }
    }

    if (cent >= 1 && cent <= 99) {
        year += cent * 100;
    } else {
        year += (year >= 70) ? 1900 : 2000;
    }

    return reunix_rtc_validate_and_to_epoch(year, month, day, hour, min, sec, out_epoch);
}

static inline void
reunix_epoch_to_calendar(unsigned int utc_epoch, int tz_offset_minutes,
                           struct reunix_calendar_time *out)
{
    int local = (int)utc_epoch + tz_offset_minutes * 60;
    unsigned int ulocal;
    unsigned int days;
    unsigned int rem;
    int year = 1970;
    int month = 1;

    if (out == 0) {
        return;
    }
    if (local < 0) {
        local = 0;
    }
    ulocal = (unsigned int)local;
    days = ulocal / 86400U;
    rem = ulocal % 86400U;

    out->hour = (int)(rem / 3600U);
    rem %= 3600U;
    out->minute = (int)(rem / 60U);
    out->second = (int)(rem % 60U);
    out->weekday = (int)((days + 4U) % 7U); /* 1970-01-01 was Thursday (4) */

    for (;;) {
        unsigned int ydays = reunix_is_leap_year(year) ? 366U : 365U;
        if (days < ydays) {
            break;
        }
        days -= ydays;
        year++;
    }
    for (month = 1; month <= 12; month++) {
        unsigned int mdays = (unsigned int)reunix_days_in_month(year, month);
        if (days < mdays) {
            break;
        }
        days -= mdays;
    }

    out->year = year;
    out->month = month;
    out->day = (int)days + 1;
}

#endif
