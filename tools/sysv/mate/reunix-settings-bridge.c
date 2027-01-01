/* ReUnix project code; not part of original AT&T Unix. */
/*
 * GSettings -> XSETTINGS bridge for the AT&T SVR4.2 MATE desktop.
 *
 * Reads the appearance keys from org.mate.interface through the GLib
 * GSettings keyfile backend and publishes them as an XSETTINGS manager on
 * _XSETTINGS_S0 so GTK 3 applications pick up the Menta theme and icon theme
 * without GTK_THEME or GSETTINGS_BACKEND environment overrides.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <glib.h>
#include <gio/gio.h>

#define BLOB_MAX 2048

static unsigned char blob[BLOB_MAX];
static size_t blob_len;

static void put_u8(unsigned char v)
{
    if (blob_len < BLOB_MAX)
        blob[blob_len++] = v;
}

static void put_u16(unsigned short v)
{
    put_u8((unsigned char)(v & 0xffU));
    put_u8((unsigned char)((v >> 8) & 0xffU));
}

static void put_u32(unsigned int v)
{
    put_u8((unsigned char)(v & 0xffU));
    put_u8((unsigned char)((v >> 8) & 0xffU));
    put_u8((unsigned char)((v >> 16) & 0xffU));
    put_u8((unsigned char)((v >> 24) & 0xffU));
}

static void pad4(void)
{
    while ((blob_len & 3U) != 0U)
        put_u8(0);
}

static void put_string_setting(const char *name, const char *value, unsigned int serial)
{
    size_t len = strlen(value);

    put_u8(1); /* XSETTINGS_TYPE_STRING */
    put_u8(0);
    put_u16((unsigned short)strlen(name));
    memcpy(blob + blob_len, name, strlen(name));
    blob_len += strlen(name);
    pad4();
    put_u32(serial);
    put_u32((unsigned int)len);
    memcpy(blob + blob_len, value, len);
    blob_len += len;
    pad4();
}

static void put_int_setting(const char *name, unsigned int value, unsigned int serial)
{
    put_u8(0); /* XSETTINGS_TYPE_INTEGER */
    put_u8(0);
    put_u16((unsigned short)strlen(name));
    memcpy(blob + blob_len, name, strlen(name));
    blob_len += strlen(name);
    pad4();
    put_u32(serial);
    put_u32(4);
    put_u32(value);
}

static char *settings_string(GSettings *settings, const char *key, const char *fallback)
{
    char *value = g_settings_get_string(settings, key);

    if (value == NULL || value[0] == '\0') {
        g_free(value);
        return g_strdup(fallback);
    }
    return value;
}

static size_t build_blob(unsigned int serial)
{
    GSettings *iface = g_settings_new("org.mate.interface");
    char *theme = settings_string(iface, "gtk-theme", "Menta");
    char *icon = settings_string(iface, "icon-theme", "menta");
    char *font = settings_string(iface, "font-name", "DejaVu Sans 10");
    gboolean menus_icons = g_settings_get_boolean(iface, "menus-have-icons");

    blob_len = 0;
    put_u8(0); /* LSBFirst */
    put_u8(0);
    put_u8(0);
    put_u8(0);
    put_u32(serial);
    put_u32(5); /* number of settings */
    put_string_setting("Net/ThemeName", theme, serial);
    put_string_setting("Net/IconThemeName", icon, serial);
    put_string_setting("Gtk/FontName", font, serial);
    put_int_setting("Gtk/ButtonImages", menus_icons ? 1U : 0U, serial);
    put_int_setting("Gtk/MenuImages", menus_icons ? 1U : 0U, serial);

    g_free(theme);
    g_free(icon);
    g_free(font);
    g_object_unref(iface);
    return blob_len;
}

static void put_text_property(Display *display, Window window, Atom atom,
                              const char *text)
{
    XChangeProperty(display, window, atom, XA_STRING, 8, PropModeReplace,
                    (const unsigned char *)text, (int)strlen(text));
}

int main(void)
{
    Display *display = XOpenDisplay(NULL);
    Window root;
    Window window;
    Atom selection;
    Atom settings_atom;
    Atom manager_atom;
    Atom pid_atom;
    unsigned int serial = 1;
    char *last_theme = NULL;
    char *last_icon = NULL;
    char *last_font = NULL;

    setvbuf(stdout, NULL, _IONBF, 0);
    if (display == NULL) {
        fprintf(stderr, "REUNIX_SETTINGS_BRIDGE cannot open display\n");
        return 1;
    }
    root = DefaultRootWindow(display);
    window = XCreateSimpleWindow(display, root, -100, -100, 1, 1, 0, 0, 0);
    selection = XInternAtom(display, "_XSETTINGS_S0", False);
    settings_atom = XInternAtom(display, "_XSETTINGS_SETTINGS", False);
    manager_atom = XInternAtom(display, "MANAGER", False);
    pid_atom = XInternAtom(display, "_XSETTINGS_PID", False);

    XSetSelectionOwner(display, selection, window, CurrentTime);
    if (XGetSelectionOwner(display, selection) != window) {
        fprintf(stderr, "REUNIX_SETTINGS_BRIDGE cannot own _XSETTINGS_S0\n");
        XCloseDisplay(display);
        return 1;
    }
    {
        char pid_text[32];
        snprintf(pid_text, sizeof(pid_text), "%ld", (long)getpid());
        put_text_property(display, window, pid_atom, pid_text);
    }

    for (;;) {
        GSettings *iface = g_settings_new("org.mate.interface");
        char *theme = settings_string(iface, "gtk-theme", "Menta");
        char *icon = settings_string(iface, "icon-theme", "menta");
        char *font = settings_string(iface, "font-name", "DejaVu Sans 10");

        g_object_unref(iface);
        if (last_theme == NULL || strcmp(theme, last_theme) != 0 ||
            last_icon == NULL || strcmp(icon, last_icon) != 0 ||
            last_font == NULL || strcmp(font, last_font) != 0) {
            size_t len = build_blob(serial);

            XChangeProperty(display, window, settings_atom, settings_atom, 8,
                            PropModeReplace, blob, (int)len);
            XFlush(display);
            {
                XEvent event;
                memset(&event, 0, sizeof(event));
                event.xclient.type = ClientMessage;
                event.xclient.window = root;
                event.xclient.message_type = manager_atom;
                event.xclient.format = 32;
                event.xclient.data.l[0] = CurrentTime;
                event.xclient.data.l[1] = (long)selection;
                event.xclient.data.l[2] = (long)window;
                XSendEvent(display, root, False, StructureNotifyMask, &event);
                XFlush(display);
            }
            printf("REUNIX_SETTINGS_BRIDGE theme=%s icon=%s font=%s\n",
                   theme, icon, font);
            serial++;
            g_free(last_theme);
            g_free(last_icon);
            g_free(last_font);
            last_theme = g_strdup(theme);
            last_icon = g_strdup(icon);
            last_font = g_strdup(font);
        }
        g_free(theme);
        g_free(icon);
        g_free(font);
        sleep(1);
    }
}
