/* ReUnix project code; not part of original AT&T Unix.
 * Read the EWMH root-window state from the ReUnix X11 server so the MATE
 * panel applet test can verify workspace and window-list behavior. */
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>

static int get_card(Display *d, Window w, const char *name, unsigned long *out)
{
    Atom a = XInternAtom(d, name, False);
    Atom type;
    int fmt;
    unsigned long n;
    unsigned long after;
    unsigned char *data = NULL;
    if (XGetWindowProperty(d, w, a, 0, 1, False, AnyPropertyType, &type,
                           &fmt, &n, &after, &data) != Success || data == NULL)
        return 0;
    if (n < 1 || fmt != 32) {
        XFree(data);
        return 0;
    }
    *out = (unsigned long)*((unsigned long *)data);
    XFree(data);
    return 1;
}

static char *get_name(Display *d, Window w)
{
    Atom a = XInternAtom(d, "_NET_WM_NAME", False);
    Atom type;
    int fmt;
    unsigned long n;
    unsigned long after;
    unsigned char *data = NULL;
    if (XGetWindowProperty(d, w, a, 0, 64, False, AnyPropertyType, &type,
                           &fmt, &n, &after, &data) != Success || data == NULL) {
        char *wm = NULL;
        if (XFetchName(d, w, &wm) && wm != NULL) {
            char *copy = strdup(wm);
            XFree(wm);
            return copy;
        }
        return NULL;
    }
    if (fmt != 8 || n == 0) {
        XFree(data);
        return NULL;
    }
    {
        char *s = calloc(n + 1, 1);
        memcpy(s, data, n);
        XFree(data);
        return s;
    }
}

static int has_wm_state(Display *d, Window w, const char *state)
{
    Atom list = XInternAtom(d, "_NET_WM_STATE", False);
    Atom want = XInternAtom(d, state, False);
    Atom type;
    int fmt;
    unsigned long n;
    unsigned long after;
    unsigned char *data = NULL;
    unsigned long i;
    int found = 0;
    if (XGetWindowProperty(d, w, list, 0, 16, False, XA_ATOM, &type, &fmt,
                           &n, &after, &data) != Success || data == NULL)
        return 0;
    if (fmt == 32) {
        Atom *atoms = (Atom *)data;
        for (i = 0; i < n; i++) {
            if (atoms[i] == want)
                found = 1;
        }
    }
    XFree(data);
    return found;
}


static void dump_tree(Display *d, Window w, int depth)
{
    Window root;
    Window parent;
    Window *kids = NULL;
    unsigned int n = 0;
    unsigned int i;

    if (depth > 3)
        return;
    if (!XQueryTree(d, w, &root, &parent, &kids, &n))
        return;
    for (i = 0; i < n; i++) {
        XWindowAttributes attrs;
        int rx = 0;
        int ry = 0;
        Window child;
        char *name;
        if (!XGetWindowAttributes(d, kids[i], &attrs))
            continue;
        XTranslateCoordinates(d, kids[i], DefaultRootWindow(d), 0, 0, &rx, &ry, &child);
        name = get_name(d, kids[i]);
        if (attrs.map_state == IsViewable && attrs.width >= 8 && attrs.height >= 8)
            printf("REUNIX_TREE depth=%d id=0x%lx x=%d y=%d w=%d h=%d name=%s\n",
                   depth, (unsigned long)kids[i], rx, ry, attrs.width, attrs.height,
                   name ? name : "?");
        free(name);
        dump_tree(d, kids[i], depth + 1);
    }
    if (kids != NULL)
        XFree(kids);
}

static int watch_events(Display *d, int seconds)
{
    Window root = DefaultRootWindow(d);
    XEvent ev;
    int i;

    XSelectInput(d, root, PropertyChangeMask);
    XFlush(d);
    for (i = 0; i < seconds * 5; i++) {
        while (XPending(d) > 0) {
            XNextEvent(d, &ev);
            if (ev.type == PropertyNotify) {
                char *name = XGetAtomName(d, ev.xproperty.atom);
                printf("REUNIX_PROP id=0x%lx atom=%s state=%d\n",
                       (unsigned long)ev.xproperty.window,
                       name ? name : "?", ev.xproperty.state);
                if (name != NULL)
                    XFree(name);
            }
        }
        usleep(200000);
    }
    return 0;
}

static int activate_by_name(Display *d, const char *want)
{
    Window root = DefaultRootWindow(d);
    Atom cl = XInternAtom(d, "_NET_CLIENT_LIST", False);
    Atom type = None;
    int fmt = 0;
    unsigned long n = 0;
    unsigned long after = 0;
    unsigned char *data = NULL;
    XEvent ev;
    Atom active = XInternAtom(d, "_NET_ACTIVE_WINDOW", False);
    unsigned long i;
    int sent = 0;

    if (XGetWindowProperty(d, root, cl, 0, 32, False, XA_WINDOW, &type, &fmt,
                           &n, &after, &data) != Success || data == NULL)
        return 1;
    if (fmt == 32) {
        Window *wins = (Window *)data;
        for (i = 0; i < n; i++) {
            char *name = get_name(d, wins[i]);
            if (name != NULL && strstr(name, want) != NULL) {
                memset(&ev, 0, sizeof(ev));
                ev.xclient.type = ClientMessage;
                ev.xclient.window = wins[i];
                ev.xclient.message_type = active;
                ev.xclient.format = 32;
                ev.xclient.data.l[0] = 1;
                ev.xclient.data.l[1] = CurrentTime;
                XSendEvent(d, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
                XFlush(d);
                printf("REUNIX_ACTIVATE_SENT id=0x%lx name=%s\n", (unsigned long)wins[i], name);
                sent = 1;
            }
            free(name);
            if (sent)
                break;
        }
    }
    XFree(data);
    return sent ? 0 : 1;
}

int main(int argc, char **argv)
{
    Display *d;

    if (argc > 1 && strcmp(argv[1], "--watch") == 0) {
        d = XOpenDisplay(NULL);
        if (d == NULL)
            return 1;
        watch_events(d, argc > 2 ? atoi(argv[2]) : 5);
        XCloseDisplay(d);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--tzinfo") == 0) {
        int tzfd = open("/usr/lib/locale/TZ/US/Eastern", 0);
        unsigned char tzbuf[64];
        int tzn = -1;
        int ti;
        if (tzfd >= 0) {
            tzn = (int)read(tzfd, tzbuf, sizeof(tzbuf));
            close(tzfd);
        }
        printf("REUNIX_TZINFO fd=%d n=%d bytes=", tzfd, tzn);
        for (ti = 0; ti < (tzn < 24 ? tzn : 24); ti++)
            printf("%02x", tzbuf[ti]);
        printf("\n");
        {
            time_t now = time(NULL);
            struct tm *tm = localtime(&now);
            const char *tz = getenv("TZ");
            printf("REUNIX_TZINFO tz=%s time=%ld hour=%d min=%d yday=%d\n",
                   tz ? tz : "(null)", (long)now,
                   tm ? tm->tm_hour : -1, tm ? tm->tm_min : -1,
                   tm ? tm->tm_yday : -1);
        }
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--activate") == 0) {
        d = XOpenDisplay(NULL);
        if (d == NULL)
            return 1;
        activate_by_name(d, argc > 2 ? argv[2] : "Alpha");
        XCloseDisplay(d);
        return 0;
    }

    d = XOpenDisplay(NULL);
    {
    Window root;
    unsigned long desktops = 0;
    unsigned long current = 0;
    unsigned long active = 0;
    Atom cl;
    Atom type;
    int fmt;
    unsigned long n;
    unsigned long after;
    unsigned char *data = NULL;

    if (d == NULL) {
        printf("REUNIX_STATE_FAIL no_display\n");
        return 1;
    }
    root = DefaultRootWindow(d);
    if (!get_card(d, root, "_NET_NUMBER_OF_DESKTOPS", &desktops))
        desktops = 0;
    if (!get_card(d, root, "_NET_CURRENT_DESKTOP", &current))
        current = 0;
    if (!get_card(d, root, "_NET_ACTIVE_WINDOW", &active))
        active = 0;
    {
        Window fw = 0;
        int revert_to = 0;
        XGetInputFocus(d, &fw, &revert_to);
        printf("REUNIX_STATE desktops=%lu current=%lu active=0x%lx focus=0x%lx\n",
               desktops, current, active, (unsigned long)fw);
    }
    cl = XInternAtom(d, "_NET_CLIENT_LIST", False);
    if (XGetWindowProperty(d, root, cl, 0, 32, False, XA_WINDOW, &type, &fmt,
                           &n, &after, &data) != Success || data == NULL) {
        printf("REUNIX_STATE_CLIENTS count=0\n");
        XCloseDisplay(d);
        return 0;
    }
    if (fmt == 32) {
        Window *wins = (Window *)data;
        unsigned long i;
        printf("REUNIX_STATE_CLIENTS count=%lu\n", n);
        for (i = 0; i < n; i++) {
            char *name = get_name(d, wins[i]);
            unsigned long wmstate = 0;
            Atom ws = XInternAtom(d, "WM_STATE", False);
            Atom wtype;
            int wfmt;
            unsigned long wn;
            unsigned long wafter;
            unsigned char *wdata = NULL;
            if (XGetWindowProperty(d, wins[i], ws, 0, 2, False, AnyPropertyType,
                                   &wtype, &wfmt, &wn, &wafter, &wdata) == Success
                && wdata != NULL) {
                if (wn >= 1 && wfmt == 32)
                    wmstate = (unsigned long)((unsigned long *)wdata)[0];
                XFree(wdata);
            }
            printf("REUNIX_STATE_CLIENT id=0x%lx name=%s wmstate=%lu "
                   "hidden=%d active=%d\n",
                   (unsigned long)wins[i], name ? name : "(null)", wmstate,
                   has_wm_state(d, wins[i], "_NET_WM_STATE_HIDDEN"),
                   (unsigned long)wins[i] == active);
            free(name);
        }
    }
    dump_tree(d, root, 0);
    XFree(data);
    XCloseDisplay(d);
    return 0;
    }
}
