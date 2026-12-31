/* ReUnix project code; not part of original AT&T / Bell Labs Unix. */

#include "reunix/app_registry.h"

#include <string.h>

static const reunix_app_entry builtin_apps[] = {
    { "ufiles", "UFiles", "/usr/bin/UFiles", "system-file-manager", REUNIX_CAT_SYSTEM,
      "Graphical file manager over True Unix filesystem", "dir", "ls,cp,mv,rm,mkdir,chmod,chown", false, false },
    { "ueditor", "UEditor", "/usr/bin/UEditor", "accessories-text-editor", REUNIX_CAT_ACCESSORIES,
      "Tabbed text editor backed by Unix text tools", ".txt,.c,.h,.sh,.md", "ed,vi,sed,diff,grep", false, false },
    { "uterminal", "UTerminal", "/usr/bin/UTerminal", "utilities-terminal", REUNIX_CAT_SYSTEM,
      "Graphical terminal running AT&T Unix shell", ".sh", "sh,tput", false, false },
    { "udrive", "UDrive", "/usr/bin/UDrive", "drive-harddisk", REUNIX_CAT_SYSTEM,
      "Browse local drives and filesystems on True Unix", "", "ls,mount,df", false, false },
    { "unote", "UNote", "/usr/bin/UNote", "accessories-text-editor", REUNIX_CAT_ACCESSORIES,
      "Quick notes editor backed by the AT&T Unix vi editor", ".txt", "vi,ed", false, false },
    { "umenueditor", "UMenuEditor", "/usr/bin/UMenuEditor", "preferences-desktop-menu", REUNIX_CAT_SYSTEM,
      "Desktop application menu editor", "", "", false, false },
    { "uarchive", "UArchive", "/usr/bin/UArchive", "package-x-generic", REUNIX_CAT_ACCESSORIES,
      "Create, browse, and extract Unix archives", ".tar,.cpio,.Z", "tar,cpio,compress", false, false },
    { "ucalculator", "UCalculator", "/usr/bin/UCalculator", "accessories-calculator", REUNIX_CAT_ACCESSORIES,
      "Scientific and standard desktop calculator", "", "hoc,expr", false, false },
    { "umonitor", "UMonitor", "/usr/bin/UMonitor", "utilities-system-monitor", REUNIX_CAT_SYSTEM,
      "Live CPU, memory, and storage telemetry monitor", "", "ps,vmstat,uname", false, false },
    { "utaskmanager", "UTaskManager", "/usr/bin/UTaskManager", "utilities-system-monitor", REUNIX_CAT_SYSTEM,
      "Process inspection and signal management", "", "ps,kill,renice", false, false },
    { "udiskusage", "UDiskUsage", "/usr/bin/UDiskUsage", "drive-harddisk", REUNIX_CAT_SYSTEM,
      "Graphical disk and directory usage analyzer", "", "df,du", false, false },
    { "ucalendar", "UCalendar", "/usr/bin/UCalendar", "x-office-calendar", REUNIX_CAT_OFFICE,
      "Monthly calendar and date planner", "", "date", false, false },
    { "uclock", "UClock", "/usr/bin/UClock", "preferences-system-time", REUNIX_CAT_ACCESSORIES,
      "Desktop clock, stopwatch, and timer", "", "date", false, false },
    { "uviewer", "UViewer", "/usr/bin/UViewer", "image-x-generic", REUNIX_CAT_GRAPHICS,
      "Image viewer for PPM, BMP, and desktop graphics", ".ppm,.bmp,.png", "", false, false },
    { "updf", "UPDF", "/usr/bin/UPDF", "application-pdf", REUNIX_CAT_OFFICE,
      "PDF document reader", ".pdf", "", false, false },
    { "upaint", "UPaint", "/usr/bin/UPaint", "applications-graphics", REUNIX_CAT_GRAPHICS,
      "Native pixel and shape drawing application", ".ppm,.bmp", "", false, false },
    { "udocumentviewer", "UDocumentViewer", "/usr/bin/UDocumentViewer", "x-office-document", REUNIX_CAT_OFFICE,
      "Structured Unix manual and document viewer", ".txt,.man,.ps", "", false, false },
    { "uscreenshot", "UScreenshot", "/usr/bin/UScreenshot", "applets-screenshooter", REUNIX_CAT_ACCESSORIES,
      "Screen, window, and region capture utility", ".ppm,.png", "", false, false },
    { "usettings", "USettings", "/usr/bin/USettings", "preferences-desktop", REUNIX_CAT_SYSTEM,
      "Desktop appearance, theme, and input settings", "", "passwd", false, false },
    { "ucontrolcenter", "UControlCenter", "/usr/bin/UControlCenter", "preferences-system", REUNIX_CAT_SYSTEM,
      "Unified system and administration settings", "", "passwd,useradd,userdel", true, false },
    { "ufontviewer", "UFontViewer", "/usr/bin/UFontViewer", "preferences-desktop-font", REUNIX_CAT_UTILITIES,
      "Inspect and preview installed desktop fonts", ".ttf,.otf,.bdf", "", false, false },
    { "uimagetools", "UImageTools", "/usr/bin/UImageTools", "applications-graphics", REUNIX_CAT_GRAPHICS,
      "Image resize, rotate, and color adjustment tools", ".ppm,.bmp,.png", "", false, false }
};

static char lower_ch(char c)
{
    if (c >= 'A' && c <= 'Z')
        return (char)(c + ('a' - 'A'));
    return c;
}

static bool str_ci_equal(const char *a, const char *b)
{
    size_t i = 0U;

    if (a == NULL || b == NULL)
        return false;
    while (a[i] != '\0' && b[i] != '\0') {
        if (lower_ch(a[i]) != lower_ch(b[i]))
            return false;
        i++;
    }
    return a[i] == '\0' && b[i] == '\0';
}

static bool str_ci_contains(const char *hay, const char *needle)
{
    size_t i;

    if (needle == NULL || needle[0] == '\0')
        return true;
    if (hay == NULL)
        return false;
    for (i = 0U; hay[i] != '\0'; i++) {
        size_t j = 0U;
        while (needle[j] != '\0' && hay[i + j] != '\0' &&
               lower_ch(hay[i + j]) == lower_ch(needle[j])) {
            j++;
        }
        if (needle[j] == '\0')
            return true;
    }
    return false;
}

static bool is_disallowed_mate_name(const char *name)
{
    static const char *const blocked[] = {
        "caja", "pluma", "engrampa", "eom", "atril",
        "mate-terminal", "mate-calc", "mate-system-monitor",
        "mate-panel", "marco", "mozo"
    };
    size_t i;

    for (i = 0U; i < sizeof(blocked) / sizeof(blocked[0]); i++) {
        if (str_ci_equal(name, blocked[i]))
            return true;
    }
    return false;
}

reunix_reg_err reunix_registry_register(reunix_app_registry *reg,
                                        const reunix_app_entry *entry)
{
    if (reg == NULL || entry == NULL || entry->id == NULL ||
        entry->display_name == NULL || entry->exec_path == NULL) {
        return REUNIX_REG_ERR_NULL;
    }
    if (entry->display_name[0] != 'U' ||
        entry->display_name[1] < 'A' || entry->display_name[1] > 'Z' ||
        is_disallowed_mate_name(entry->display_name) ||
        is_disallowed_mate_name(entry->id)) {
        return REUNIX_REG_ERR_INVALID_NAME;
    }
    if (reunix_registry_find(reg, entry->id) != NULL)
        return REUNIX_REG_ERR_DUPLICATE;
    if (reg->count >= REUNIX_MAX_DESKTOP_APPS)
        return REUNIX_REG_ERR_FULL;

    reg->entries[reg->count++] = *entry;
    return REUNIX_REG_OK;
}

void reunix_registry_init(reunix_app_registry *reg)
{
    size_t i;

    if (reg == NULL)
        return;
    memset(reg, 0, sizeof(*reg));
    for (i = 0U; i < sizeof(builtin_apps) / sizeof(builtin_apps[0]); i++)
        (void)reunix_registry_register(reg, &builtin_apps[i]);
}

const reunix_app_entry *reunix_registry_find(const reunix_app_registry *reg,
                                             const char *id)
{
    size_t i;

    if (reg == NULL || id == NULL)
        return NULL;
    for (i = 0U; i < reg->count; i++) {
        if (strcmp(reg->entries[i].id, id) == 0)
            return &reg->entries[i];
    }
    return NULL;
}

const reunix_app_entry *reunix_registry_for_extension(const reunix_app_registry *reg,
                                                      const char *ext)
{
    size_t i;

    if (reg == NULL || ext == NULL || ext[0] == '\0')
        return NULL;
    for (i = 0U; i < reg->count; i++) {
        if (reg->entries[i].extensions != NULL &&
            str_ci_contains(reg->entries[i].extensions, ext)) {
            return &reg->entries[i];
        }
    }
    return NULL;
}

size_t reunix_registry_search(const reunix_app_registry *reg, const char *query,
                              const reunix_app_entry **out, size_t max_out)
{
    size_t matches = 0U;
    size_t i;

    if (reg == NULL)
        return 0U;
    for (i = 0U; i < reg->count; i++) {
        const reunix_app_entry *e = &reg->entries[i];

        if (!(str_ci_contains(e->display_name, query) ||
              str_ci_contains(e->id, query) ||
              str_ci_contains(e->description, query) ||
              str_ci_contains(e->unix_backend, query))) {
            continue;
        }
        if (out != NULL && matches < max_out)
            out[matches] = e;
        matches++;
    }
    return matches;
}
