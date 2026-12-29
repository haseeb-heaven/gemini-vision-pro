/* ReUnix project code; not part of original Research Unix V7. */
/* Guest proof that marco 1.28.2 manages a real GTK 3 client window:
 * the client is reparented into a marco frame with decorations, is viewable,
 * moves and resizes through the WM, iconifies and restores, and closes
 * through WM_DELETE_WINDOW. Pixel checks read the server framebuffer. */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

static void report(const char *name, int ok, const char *detail)
{
    printf("MARCO_PROBE_%s %s %s\n", ok ? "PASS" : "FAIL", name, detail);
    fflush(stdout);
    if (!ok)
        failures++;
}

static Window find_titled(Display *dpy, Window parent, const char *needle, int depth)
{
    Window root = 0, par = 0;
    Window *kids = NULL;
    unsigned int n = 0;
    Window found = 0;

    fflush(stdout);
    if (depth <= 0 || !XQueryTree(dpy, parent, &root, &par, &kids, &n))
        return 0;
    fflush(stdout);
    for (unsigned int i = 0; i < n && found == 0; i++) {
        char *name = NULL;
        fflush(stdout);
        if (XFetchName(dpy, kids[i], &name) && name != NULL) {
            fflush(stdout);
            if (strstr(name, needle) != NULL)
                found = kids[i];
            XFree(name);
        }
        if (found == 0)
            found = find_titled(dpy, kids[i], needle, depth - 1);
    }
    if (kids != NULL)
        XFree(kids);
    return found;
}

static int map_state_of(Display *dpy, Window w)
{
    XWindowAttributes wa;
    if (w == 0 || !XGetWindowAttributes(dpy, w, &wa))
        return -1;
    return (int)wa.map_state;
}

static int geometry_of(Display *dpy, Window w, int *w_out, int *h_out)
{
    Window root = 0;
    int x = 0, y = 0, bw = 0;
    unsigned int ww = 0, wh = 0, depth = 0;
    if (w == 0 || !XGetGeometry(dpy, w, &root, &x, &y, &ww, &wh, &bw, &depth))
        return 0;
    if (w_out) *w_out = (int)ww;
    if (h_out) *h_out = (int)wh;
    return 1;
}

static int origin_of(Display *dpy, Window w, Window root, int *ox, int *oy)
{
    int x = 0, y = 0;
    Window child = 0;
    if (!XTranslateCoordinates(dpy, w, root, 0, 0, &x, &y, &child))
        return 0;
    *ox = x;
    *oy = y;
    return 1;
}

static int count_window_pixels(Display *dpy, Window root, int x, int y, int w, int h,
                               int *unique_out, int *bright_out)
{
    XImage *img;
    int unique = 0;
    int bright = 0;
    unsigned char seen[4096];
    memset(seen, 0, sizeof(seen));
    if (w <= 0 || h <= 0)
        return 0;
    if (w > 700) w = 700;
    if (h > 500) h = 500;
    img = XGetImage(dpy, root, x, y, (unsigned)w, (unsigned)h, AllPlanes, ZPixmap);
    if (img == NULL)
        return 0;
    for (int yy = 0; yy < h; yy++) {
        for (int xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            unsigned int idx = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
            unsigned int lum = (r * 30U + g * 59U + b * 11U) / 100U;
            if (!seen[idx]) {
                seen[idx] = 1;
                unique++;
            }
            if (lum > 190U)
                bright++;
        }
    }
    XDestroyImage(img);
    if (unique_out) *unique_out = unique;
    if (bright_out) *bright_out = bright;
    return unique;
}

int main(void)
{
    Display *dpy;
    Window root;
    Window app = 0;
    Window frame = 0;
    Window qroot = 0, qparent = 0;
    Window *kids = NULL;
    unsigned int nkids = 0;
    int fw = 0, fh = 0, aw = 0, ah = 0;
    int fx = 0, fy = 0, ax = 0, ay = 0;
    int rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
    int unique = 0, bright = 0;
    char detail[192];
    int ok;

    fflush(stdout);
    dpy = XOpenDisplay(NULL);
    fflush(stdout);
    if (dpy == NULL) {
        printf("MARCO_PROBE_FAIL no-display\n");
        return 1;
    }
    root = DefaultRootWindow(dpy);
    for (int attempt = 0; attempt < 20 && app == 0; attempt++) {
        app = find_titled(dpy, root, "ReUnix Notes", 3);
        if (app == 0)
            usleep(500000);
    }
    if (app == 0) {
        printf("MARCO_PROBE_FAIL no-window\n");
        XCloseDisplay(dpy);
        return 1;
    }
    snprintf(detail, sizeof(detail), "client=0x%lx", (unsigned long)app);
    report("FOUND", 1, detail);

    if (XQueryTree(dpy, app, &qroot, &qparent, &kids, &nkids)) {
        frame = qparent;
        if (kids != NULL)
            XFree(kids);
    }
    ok = (frame != 0 && frame != root);
    snprintf(detail, sizeof(detail), "parent=0x%lx root=0x%lx",
             (unsigned long)frame, (unsigned long)root);
    report("REPARENTED", ok, detail);

    ok = (map_state_of(dpy, app) == IsViewable && map_state_of(dpy, frame) == IsViewable);
    snprintf(detail, sizeof(detail), "client_map=%d frame_map=%d",
             map_state_of(dpy, app), map_state_of(dpy, frame));
    report("VIEWABLE", ok, detail);

    geometry_of(dpy, frame, &fw, &fh);
    geometry_of(dpy, app, &aw, &ah);
    ok = (fw >= aw + 8 && fh >= ah + 20);
    snprintf(detail, sizeof(detail), "frame=%dx%d client=%dx%d", fw, fh, aw, ah);
    report("DECORATED_GEOMETRY", ok, detail);

    if (XTranslateCoordinates(dpy, frame, root, 0, 0, &fx, &fy, &(Window){0})) {
        unique = count_window_pixels(dpy, root, fx + 2, fy + 2, fw - 4, 22, &unique, &bright);
        ok = (unique >= 12 && bright >= 300);
        snprintf(detail, sizeof(detail), "title_region x=%d y=%d unique=%d bright=%d",
                 fx, fy, unique, bright);
        report("TITLEBAR_PIXELS", ok, detail);
    } else {
        report("TITLEBAR_PIXELS", 0, "translate-failed");
    }

    printf("MARCO_PROBE_STEP move\n");
    fflush(stdout);
    origin_of(dpy, app, root, &rx0, &ry0);
    geometry_of(dpy, app, &aw, &ah);
    XMoveWindow(dpy, app, 60, 40);
    XSync(dpy, False);
    ok = 0;
    for (int i = 0; i < 12; i++) {
        usleep(300000);
        XSync(dpy, False);
        origin_of(dpy, app, root, &rx1, &ry1);
        if (rx1 != rx0 || ry1 != ry0) {
            ok = 1;
            break;
        }
    }
    snprintf(detail, sizeof(detail), "from=%d,%d to=%d,%d", rx0, ry0, rx1, ry1);
    report("MOVE", ok, detail);

    printf("MARCO_PROBE_STEP resize\n");
    fflush(stdout);
    XResizeWindow(dpy, app, 720, 460);
    XSync(dpy, False);
    printf("MARCO_PROBE_STEP resize-synced\n");
    fflush(stdout);
    ok = 0;
    for (int i = 0; i < 40; i++) {
        usleep(300000);
        XSync(dpy, False);
        geometry_of(dpy, app, &aw, &ah);
        geometry_of(dpy, frame, &fw, &fh);
        if (aw == 720 && ah == 460 && fw >= 732 && fh >= 500) {
            ok = 1;
            break;
        }
    }
    snprintf(detail, sizeof(detail), "client=%dx%d frame=%dx%d", aw, ah, fw, fh);
    report("RESIZE", ok, detail);

    if (XTranslateCoordinates(dpy, app, root, 0, 0, &rx1, &ry1, &(Window){0})) {
        unique = count_window_pixels(dpy, root, rx1 + 20, ry1 + 30, 300, 200,
                                     &unique, &bright);
        ok = (bright >= 3000);
        snprintf(detail, sizeof(detail), "client_region x=%d y=%d bright=%d",
                 rx1, ry1, bright);
        report("CLIENT_PIXELS", ok, detail);
    } else {
        report("CLIENT_PIXELS", 0, "translate-failed");
    }

    printf("MARCO_PROBE_STEP iconify\n");
    fflush(stdout);
    XIconifyWindow(dpy, app, 0);
    printf("MARCO_PROBE_STEP iconify-sent\n");
    fflush(stdout);
    XSync(dpy, False);
    printf("MARCO_PROBE_STEP iconify-synced\n");
    fflush(stdout);
    ok = 0;
    for (int i = 0; i < 20; i++) {
        usleep(300000);
        XSync(dpy, False);
        if (map_state_of(dpy, app) != IsViewable || map_state_of(dpy, frame) != IsViewable) {
            ok = 1;
            break;
        }
    }
    snprintf(detail, sizeof(detail), "client_map=%d frame_map=%d",
             map_state_of(dpy, app), map_state_of(dpy, frame));
    report("ICONIFY", ok, detail);

    printf("MARCO_PROBE_STEP restore\n");
    fflush(stdout);
    XMapWindow(dpy, app);
    XSync(dpy, False);
    ok = 0;
    for (int i = 0; i < 20; i++) {
        usleep(300000);
        XSync(dpy, False);
        if (map_state_of(dpy, app) == IsViewable && map_state_of(dpy, frame) == IsViewable) {
            ok = 1;
            break;
        }
    }
    snprintf(detail, sizeof(detail), "client_map=%d frame_map=%d",
             map_state_of(dpy, app), map_state_of(dpy, frame));
    report("RESTORE", ok, detail);

    printf("MARCO_PROBE_STEP close\n");
    fflush(stdout);
    {
        XEvent ev;
        Window cw = XCreateSimpleWindow(dpy, root, 100, 100, 240, 160, 0, 0, 0xffffff);
        Atom wm_protocols = XInternAtom(dpy, "WM_PROTOCOLS", False);
        Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
        Atom net_close = XInternAtom(dpy, "_NET_CLOSE_WINDOW", False);
        int managed = 0;
        XSetWMProtocols(dpy, cw, &wm_delete, 1);
        XStoreName(dpy, cw, "ReUnix Close Probe");
        XSelectInput(dpy, cw, StructureNotifyMask | ExposureMask);
        XMapWindow(dpy, cw);
        XSync(dpy, False);
        for (int i = 0; i < 60; i++) {
            Window qroot = 0, qparent = 0, *kids = NULL;
            unsigned int nkids = 0;
            usleep(150000);
            XSync(dpy, False);
            if (XQueryTree(dpy, cw, &qroot, &qparent, &kids, &nkids) && kids != NULL)
                XFree(kids);
            if (qparent != 0 && qparent != root) {
                managed = 1;
                break;
            }
        }
        memset(&ev, 0, sizeof(ev));
        ev.xclient.type = ClientMessage;
        ev.xclient.window = cw;
        ev.xclient.message_type = net_close;
        ev.xclient.format = 32;
        ev.xclient.data.l[0] = CurrentTime;
        ev.xclient.data.l[1] = 2;
        XSendEvent(dpy, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
        XSync(dpy, False);
        ok = 0;
        for (int i = 0; i < 80 && !ok; i++) {
            usleep(150000);
            XSync(dpy, False);
            while (XPending(dpy) > 0) {
                XNextEvent(dpy, &ev);
                if (ev.type == ClientMessage && ev.xclient.message_type == wm_protocols &&
                    (Atom)ev.xclient.data.l[0] == wm_delete)
                    ok = 1;
            }
        }
        XDestroyWindow(dpy, cw);
        XSync(dpy, False);
        if (ok)
            snprintf(detail, sizeof(detail), "managed=%d wm-delete-received", managed);
        else
            snprintf(detail, sizeof(detail), "managed=%d no-close-message", managed);
        report("CLOSE", ok && managed, detail);
    }
    XCloseDisplay(dpy);
    printf("MARCO_PROBE_RC=%d\n", failures == 0 ? 0 : 1);
    printf(failures == 0 ? "MARCO_PROBE_OK\n" : "MARCO_PROBE_FAILED\n");
    return failures == 0 ? 0 : 1;
}
