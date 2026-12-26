/* ReUnix project code; not part of original Research Unix V7. */

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "reunix/version.h"

#include "test_harness.h"

#ifndef REUNIX_VERSION_FILE
#define REUNIX_VERSION_FILE "VERSION"
#endif

static bool read_version_file(char *buffer, size_t capacity)
{
    FILE *file = fopen(REUNIX_VERSION_FILE, "rb");
    size_t length;

    if (file == NULL)
        return false;

    length = fread(buffer, 1, capacity - 1, file);
    buffer[length] = '\0';
    fclose(file);

    while (length > 0 && (buffer[length - 1] == '\n' || buffer[length - 1] == '\r' ||
                          buffer[length - 1] == ' ' || buffer[length - 1] == '\t')) {
        buffer[length - 1] = '\0';
        length--;
    }

    return true;
}

void ude_test_version(void)
{
    char file_version[64];

    UDE_CHECK(read_version_file(file_version, sizeof(file_version)));
    UDE_CHECK(strcmp(file_version, REUNIX_VERSION) == 0);
    UDE_CHECK(strstr(REUNIX_VERSION, REUNIX_VERSION_STAGE) != NULL);
    UDE_CHECK_EQUAL_INT(REUNIX_VERSION_MAJOR, 0);
    UDE_CHECK_EQUAL_INT(REUNIX_VERSION_MINOR, 2);
    UDE_CHECK_EQUAL_INT(REUNIX_VERSION_PATCH, 1);
}
