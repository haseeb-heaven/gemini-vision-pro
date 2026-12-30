/* ReUnix project code; not part of original AT&T / Bell Labs Unix. */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "reunix/app_registry.h"

int main(void)
{
    reunix_app_registry reg;
    const reunix_app_entry *out[32];
    const reunix_app_entry *found;
    reunix_app_entry dup = {
        "ufiles", "UFiles", "/usr/bin/ufiles", "folder", REUNIX_CAT_SYSTEM,
        "Duplicate", "", "", false, false
    };
    reunix_app_entry mate_clash = {
        "pluma", "Pluma", "/usr/bin/pluma", "edit", REUNIX_CAT_ACCESSORIES,
        "Competing MATE editor", "", "", false, false
    };
    reunix_app_entry wrong_case = {
        "unote", "Unote", "/usr/bin/Unote", "edit", REUNIX_CAT_ACCESSORIES,
        "Wrong U-prefix casing", "", "", false, false
    };
    size_t i;

    reunix_registry_init(&reg);
    assert(reg.count == 22U);

    for (i = 0U; i < reg.count; i++) {
        assert(reg.entries[i].display_name[0] == 'U');
        assert(reg.entries[i].display_name[1] >= 'A' &&
               reg.entries[i].display_name[1] <= 'Z');
        assert(strncmp(reg.entries[i].exec_path, "/usr/bin/U", 10) == 0);
        assert(strcmp(reg.entries[i].exec_path + 9,
                      reg.entries[i].display_name) == 0);
        assert(!reg.entries[i].available);
    }

    assert(reunix_registry_register(&reg, &dup) == REUNIX_REG_ERR_DUPLICATE);
    assert(reunix_registry_register(&reg, &mate_clash) == REUNIX_REG_ERR_INVALID_NAME);
    assert(reunix_registry_register(&reg, &wrong_case) == REUNIX_REG_ERR_INVALID_NAME);

    found = reunix_registry_for_extension(&reg, ".tar");
    assert(found != NULL && strcmp(found->id, "uarchive") == 0);
    found = reunix_registry_for_extension(&reg, ".pdf");
    assert(found != NULL && strcmp(found->id, "updf") == 0);

    assert(reunix_registry_search(&reg, "ed,vi", out, 32) == 1U);
    assert(strcmp(out[0]->display_name, "UEditor") == 0);

    printf("desktop-registry tests passed (%zu apps)\n", reg.count);
    return 0;
}
