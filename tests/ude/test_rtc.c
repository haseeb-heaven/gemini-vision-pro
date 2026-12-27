/* ReUnix project code; not part of original Research Unix V7. */

#include <stdint.h>
#include "reunix/rtc_math.h"
#include "test_harness.h"

void ude_test_rtc(void)
{
    uint32_t epoch = 0U;
    struct reunix_calendar_time cal;

    /* 1. BCD 24-hour mode: 2026-12-08 09:45:30 UTC */
    UDE_CHECK(reunix_rtc_decode_registers(0x30U, 0x45U, 0x09U, 0x08U, 0x12U, 0x26U, 0x20U,
                                          0x02U, &epoch));
    reunix_epoch_to_calendar(epoch, 0, &cal);
    UDE_CHECK_EQUAL_INT(2026, cal.year);
    UDE_CHECK_EQUAL_INT(12, cal.month);
    UDE_CHECK_EQUAL_INT(8, cal.day);
    UDE_CHECK_EQUAL_INT(9, cal.hour);
    UDE_CHECK_EQUAL_INT(45, cal.minute);
    UDE_CHECK_EQUAL_INT(30, cal.second);

    /* 2. UTC+05:30 (IST = +330 min) conversion -> 15:15:30 */
    reunix_epoch_to_calendar(epoch, 330, &cal);
    UDE_CHECK_EQUAL_INT(2026, cal.year);
    UDE_CHECK_EQUAL_INT(12, cal.month);
    UDE_CHECK_EQUAL_INT(8, cal.day);
    UDE_CHECK_EQUAL_INT(15, cal.hour);
    UDE_CHECK_EQUAL_INT(15, cal.minute);
    UDE_CHECK_EQUAL_INT(30, cal.second);

    /* 3. Binary mode + 12-hour midnight (12:00:00 AM) and noon (12:00:00 PM) */
    UDE_CHECK(reunix_rtc_decode_registers(0U, 0U, 12U, 1U, 1U, 25U, 20U, 0x04U, &epoch));
    reunix_epoch_to_calendar(epoch, 0, &cal);
    UDE_CHECK_EQUAL_INT(0, cal.hour);

    UDE_CHECK(reunix_rtc_decode_registers(0U, 0U, 0x80U | 12U, 1U, 1U, 25U, 20U, 0x04U, &epoch));
    reunix_epoch_to_calendar(epoch, 0, &cal);
    UDE_CHECK_EQUAL_INT(12, cal.hour);

    /* 4. Leap year validation: 2024-02-29 valid, 2026-02-29 invalid */
    UDE_CHECK(reunix_rtc_validate_and_to_epoch(2024, 2, 29, 23, 59, 59, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 2, 29, 12, 0, 0, &epoch));

    /* 5. Invalid BCD / out-of-range registers rejected */
    UDE_CHECK(!reunix_rtc_decode_registers(0x70U, 0x00U, 0x10U, 0x01U, 0x01U, 0x26U, 0x20U,
                                           0x02U, &epoch));
    UDE_CHECK(!reunix_rtc_decode_registers(0x00U, 0x00U, 0x10U, 0x32U, 0x01U, 0x26U, 0x20U,
                                           0x02U, &epoch));

    /* 6. Boundary vectors: epoch 0 and the 2099 calendar ceiling. */
    UDE_CHECK(reunix_rtc_decode_registers(0x00U, 0x00U, 0x00U, 0x01U, 0x01U, 0x70U, 0x19U,
                                          0x02U, &epoch));
    UDE_CHECK_EQUAL_INT(0, (int)epoch);
    UDE_CHECK(reunix_rtc_decode_registers(0x59U, 0x59U, 0x23U, 0x31U, 0x12U, 0x99U, 0x20U,
                                          0x02U, &epoch));
    UDE_CHECK(epoch == 4102444799U);
    UDE_CHECK(!reunix_rtc_decode_registers(0x00U, 0x00U, 0x00U, 0x01U, 0x01U, 0x00U, 0x21U,
                                           0x02U, &epoch));

    /* 7. Calendar validation boundaries. */
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 4, 31, 0, 0, 0, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 13, 1, 0, 0, 0, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 1, 1, 24, 0, 0, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 1, 1, 0, 60, 0, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2026, 1, 1, 0, 0, 60, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(1900, 1, 1, 0, 0, 0, &epoch));
    UDE_CHECK(reunix_rtc_validate_and_to_epoch(2000, 2, 29, 0, 0, 0, &epoch));
    UDE_CHECK(!reunix_rtc_validate_and_to_epoch(2100, 2, 29, 0, 0, 0, &epoch));

    /* 8. Binary-mode invalid values and 12-hour clock boundaries. */
    UDE_CHECK(!reunix_rtc_decode_registers(0U, 0U, 24U, 1U, 1U, 26U, 20U, 0x06U, &epoch));
    UDE_CHECK(!reunix_rtc_decode_registers(0U, 60U, 0U, 1U, 1U, 26U, 20U, 0x06U, &epoch));
    UDE_CHECK(!reunix_rtc_decode_registers(0U, 0U, 0U, 1U, 1U, 26U, 20U, 0x02U, &epoch));
    UDE_CHECK(reunix_rtc_decode_registers(0x30U, 0x45U, 0x12U, 0x05U, 0x06U, 0x26U, 0x20U,
                                          0x00U, &epoch));
    reunix_epoch_to_calendar(epoch, 0, &cal);
    UDE_CHECK_EQUAL_INT(0, cal.hour);
    UDE_CHECK_EQUAL_INT(45, cal.minute);
    UDE_CHECK(reunix_rtc_decode_registers(0x30U, 0x45U, 0x80U | 0x12U, 0x05U, 0x06U, 0x26U, 0x20U,
                                          0x00U, &epoch));
    reunix_epoch_to_calendar(epoch, 0, &cal);
    UDE_CHECK_EQUAL_INT(12, cal.hour);
}
