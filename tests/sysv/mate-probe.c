/* ReUnix project code; not part of original Research Unix V7. */
/*
 * Guest regression probe for the upstream MATE desktop library
 * (mate-desktop 1.28.3) cross-built for AT&T SVR4.2 over the ReUnix
 * 32-bit x86 sysroot and the GTK 3 chain (issue #573).
 *
 * It exercises real upstream libmate-desktop code paths that do not need an
 * X display: parsing a .desktop entry from a string, reading its attributes
 * and resolving its entry type.
 */
#include <stdio.h>
#include <string.h>
#include <mate-desktop/mate-desktop-item.h>

int
main(void)
{
    MateDesktopItem *item;
    const char *name;
    const char *exec;
    MateDesktopItemType type;
    int rc = 0;

    item = mate_desktop_item_new_from_string("reunix-probe.desktop",
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=ReUnix Mate Probe\n"
        "Exec=/bin/true\n"
        "Terminal=false\n",
        -1, 0, NULL);
    if (item == NULL) {
        printf("REUNIX_MATE_DESKTOP_ITEM=FAIL\n");
        return 1;
    }

    name = mate_desktop_item_get_string(item, MATE_DESKTOP_ITEM_NAME);
    exec = mate_desktop_item_get_string(item, MATE_DESKTOP_ITEM_EXEC);
    type = mate_desktop_item_get_entry_type(item);
    printf("REUNIX_MATE_DESKTOP_ITEM name=%s exec=%s type=%d\n",
           name ? name : "(null)", exec ? exec : "(null)", (int)type);
    if (name == NULL || strcmp(name, "ReUnix Mate Probe") != 0)
        rc = 1;
    if (type != MATE_DESKTOP_ITEM_TYPE_APPLICATION)
        rc = 1;
    if (exec == NULL || strcmp(exec, "/bin/true") != 0)
        rc = 1;

    mate_desktop_item_unref(item);
    printf("REUNIX_MATE_DESKTOP_RC=%d\n", rc);
    printf(rc == 0 ? "REUNIX_MATE_DESKTOP_OK\n" : "REUNIX_MATE_DESKTOP_FAILED\n");
    return rc;
}
