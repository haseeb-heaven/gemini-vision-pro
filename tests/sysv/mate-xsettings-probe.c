/* ReUnix project code; not part of original AT&T Unix. */
/*
 * Read the XSETTINGS manager published on _XSETTINGS_S0 and report the
 * Net/ThemeName and Net/IconThemeName settings as guest markers.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>

static unsigned int rd32(const unsigned char *p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
           ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

static unsigned short rd16(const unsigned char *p)
{
    return (unsigned short)(p[0] | (p[1] << 8));
}

int main(void)
{
    Display *display;
    Atom selection;
    Atom settings_atom;
    Atom pid_atom;
    Window owner;
    Atom type = None;
    int format = 0;
    unsigned long nitems = 0;
    unsigned long after = 0;
    unsigned char *data = NULL;
    unsigned char *blob;
    char theme[256] = "";
    char icon[256] = "";
    unsigned int serial;
    unsigned int count;
    size_t pos;
    size_t end;
    unsigned int i;

    setvbuf(stdout, NULL, _IONBF, 0);
    display = XOpenDisplay(NULL);
    if (display == NULL) {
        fprintf(stderr, "REUNIX_XSETTINGS_NO_DISPLAY\n");
        return 1;
    }
    selection = XInternAtom(display, "_XSETTINGS_S0", False);
    settings_atom = XInternAtom(display, "_XSETTINGS_SETTINGS", False);
    pid_atom = XInternAtom(display, "_XSETTINGS_PID", False);
    owner = XGetSelectionOwner(display, selection);
    if (owner == None) {
        printf("REUNIX_XSETTINGS_OWNER none\n");
        XCloseDisplay(display);
        return 1;
    }
    printf("REUNIX_XSETTINGS_OWNER window=0x%lx\n", (unsigned long)owner);
    if (XGetWindowProperty(display, owner, pid_atom, 0, 32, False,
                           XA_STRING, &type, &format, &nitems, &after,
                           &data) == Success && data != NULL && nitems > 0) {
        printf("REUNIX_XSETTINGS_PID %.*s\n", (int)nitems, (char *)data);
        XFree(data);
        data = NULL;
    }
    if (XGetWindowProperty(display, owner, settings_atom, 0, 8192, False,
                           AnyPropertyType, &type, &format, &nitems, &after,
                           &data) != Success || data == NULL || nitems < 12) {
        printf("REUNIX_XSETTINGS_NO_BLOB\n");
        XCloseDisplay(display);
        return 1;
    }
    blob = data;
    end = nitems;
    serial = rd32(blob + 4);
    count = rd32(blob + 8);
    printf("REUNIX_XSETTINGS_BLOB bytes=%lu count=%u\n",
           (unsigned long)nitems, (unsigned)count);
    pos = 12;
    for (i = 0; i < count && pos + 4 <= end; i++) {
        unsigned char type_id = blob[pos];
        unsigned short name_len = rd16(blob + pos + 2);
        const char *name;
        pos += 4;
        if (pos + name_len > end)
            break;
        name = (const char *)(blob + pos);
        pos += name_len;
        pos = (pos + 3U) & ~3U;
        if (pos + 4 > end)
            break;
        pos += 4; /* serial */
        if (type_id == 0) {
            pos += 4;
        } else if (type_id == 1) {
            unsigned int len;
            if (pos + 4 > end)
                break;
            len = rd32(blob + pos);
            pos += 4;
            if (pos + len > end)
                break;
            if ((size_t)name_len == strlen("Net/ThemeName") &&
                memcmp(name, "Net/ThemeName", name_len) == 0) {
                size_t copy = len < sizeof(theme) - 1 ? len : sizeof(theme) - 1;
                memcpy(theme, blob + pos, copy);
                theme[copy] = '\0';
            }
            if ((size_t)name_len == strlen("Net/IconThemeName") &&
                memcmp(name, "Net/IconThemeName", name_len) == 0) {
                size_t copy = len < sizeof(icon) - 1 ? len : sizeof(icon) - 1;
                memcpy(icon, blob + pos, copy);
                icon[copy] = '\0';
            }
            pos += len;
            pos = (pos + 3U) & ~3U;
        } else if (type_id == 2) {
            pos += 8;
        } else {
            break;
        }
    }
    XFree(data);
    printf("REUNIX_XSETTINGS_SERIAL %u\n", serial);
    printf("REUNIX_XSETTINGS_THEME %s\n", theme);
    printf("REUNIX_XSETTINGS_ICON %s\n", icon);
    XCloseDisplay(display);
    if (theme[0] == '\0') {
        printf("REUNIX_XSETTINGS_INCOMPLETE\n");
        return 1;
    }
    printf("REUNIX_XSETTINGS_OK\n");
    return 0;
}
