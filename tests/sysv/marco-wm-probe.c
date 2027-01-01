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

static int count_dark_pixels(Display *dpy, Window root, int x, int y, int w, int h,
                             int *total_out)
{
    XImage *img;
    int dark = 0;
    int total = 0;
    if (w <= 0 || h <= 0)
        return 0;
    img = XGetImage(dpy, root, x, y, (unsigned)w, (unsigned)h, AllPlanes, ZPixmap);
    if (img == NULL)
        return 0;
    for (int yy = 0; yy < h; yy++) {
        for (int xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            unsigned int lum = (r * 30U + g * 59U + b * 11U) / 100U;
            total++;
            if (lum < 110U)
                dark++;
        }
    }
    XDestroyImage(img);
    if (total_out) *total_out = total;
    return dark;
}

static int count_light_pixels(Display *dpy, Window root, int x, int y, int w, int h)
{
    XImage *img;
    int light = 0;
    if (w <= 0 || h <= 0)
        return 0;
    img = XGetImage(dpy, root, x, y, (unsigned)w, (unsigned)h, AllPlanes, ZPixmap);
    if (img == NULL)
        return 0;
    for (int yy = 0; yy < h; yy++) {
        for (int xx = 0; xx < w; xx++) {
            unsigned long px = XGetPixel(img, xx, yy);
            unsigned int r = (unsigned int)((px >> 16) & 0xffUL);
            unsigned int g = (unsigned int)((px >> 8) & 0xffUL);
            unsigned int b = (unsigned int)(px & 0xffUL);
            unsigned int lum = (r * 30U + g * 59U + b * 11U) / 100U;
            if (lum > 170U)
                light++;
        }
    }
    XDestroyImage(img);
    return light;
}

static void send_net_wm_state(Display *dpy, Window app, int add)
{
    XEvent ev;
    Atom state = XInternAtom(dpy, "_NET_WM_STATE", False);
    Atom max_h = XInternAtom(dpy, "_NET_WM_STATE_MAXIMIZED_HORZ", False);
    Atom max_v = XInternAtom(dpy, "_NET_WM_STATE_MAXIMIZED_VERT", False);
    memset(&ev, 0, sizeof(ev));
    ev.xclient.type = ClientMessage;
    ev.xclient.window = app;
    ev.xclient.message_type = state;
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = add ? 1 : 0;
    ev.xclient.data.l[1] = (long)max_h;
    ev.xclient.data.l[2] = (long)max_v;
    ev.xclient.data.l[3] = 2;
    XSendEvent(dpy, DefaultRootWindow(dpy), False,
               SubstructureRedirectMask | SubstructureNotifyMask, &ev);
    XSync(dpy, False);
}

static void request_active_window(Display *dpy, Window win)
{
    XEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.xclient.type = ClientMessage;
    ev.xclient.window = win;
    ev.xclient.message_type = XInternAtom(dpy, "_NET_ACTIVE_WINDOW", False);
    ev.xclient.format = 32;
    ev.xclient.data.l[0] = 2;
    ev.xclient.data.l[1] = (long)CurrentTime;
    XSendEvent(dpy, DefaultRootWindow(dpy), False,
               SubstructureRedirectMask | SubstructureNotifyMask, &ev);
    XSync(dpy, False);
}

static int focus_on(Display *dpy, Window client, Window frame)
{
    Window f = 0;
    int revert = 0;
    XGetInputFocus(dpy, &f, &revert);
    return (f != 0 && (f == client || f == frame));
}

static Window find_popup(Display *dpy, Window root, Window a, Window aframe,
                         Window b, Window bframe, int *px, int *py, int *pw, int *ph)
{
    Window qroot = 0, qpar = 0, *kids = NULL;
    unsigned int n = 0;
    Window found = 0;
    if (!XQueryTree(dpy, root, &qroot, &qpar, &kids, &n))
        return 0;
    for (unsigned int i = 0; i < n; i++) {
        Window k = kids[i];
        XWindowAttributes wa;
        if (k == a || k == aframe || k == b || k == bframe)
            continue;
        if (!XGetWindowAttributes(dpy, k, &wa))
            continue;
        if (wa.map_state != IsViewable || !wa.override_redirect)
            continue;
        if (wa.width < 80 || wa.height < 30)
            continue;
        found = k;
        if (px) *px = wa.x;
        if (py) *py = wa.y;
        if (pw) *pw = wa.width;
        if (ph) *ph = wa.height;
        break;
    }
    if (kids != NULL)
        XFree(kids);
    return found;
}

static int prop_contains(Display *dpy, Window root, const char *name, Window win)
{
    Atom atom = XInternAtom(dpy, name, False);
    Atom type = 0;
    int format = 0;
    unsigned long n = 0;
    unsigned long after = 0;
    unsigned char *data = NULL;
    int found = 0;
    if (XGetWindowProperty(dpy, root, atom, 0, 64, False, AnyPropertyType,
                           &type, &format, &n, &after, &data) != Success)
        return 0;
    if (data != NULL && format == 32 &&
        type == XInternAtom(dpy, "WINDOW", False)) {
        unsigned long *ids = (unsigned long *)data;
        for (unsigned long i = 0; i < n; i++) {
            if (ids[i] == win)
                found = 1;
        }
    }
    if (data != NULL)
        XFree(data);
    return found;
}

static void dump_popups(Display *dpy, Window root, Window a, Window af,
                        Window b, Window bf)
{
    Window qroot = 0, qpar = 0, *kids = NULL;
    unsigned int n = 0;
    if (!XQueryTree(dpy, root, &qroot, &qpar, &kids, &n))
        return;
    for (unsigned int i = 0; i < n; i++) {
        XWindowAttributes wa;
        if (kids[i] == a || kids[i] == af || kids[i] == b || kids[i] == bf)
            continue;
        if (!XGetWindowAttributes(dpy, kids[i], &wa))
            continue;
        printf("MARCO_PROBE_WIN id=0x%lx map=%d ovr=%d geom=%dx%d+%d+%d\n",
               (unsigned long)kids[i], wa.map_state, wa.override_redirect,
               wa.width, wa.height, wa.x, wa.y);
        fflush(stdout);
    }
    if (kids != NULL)
        XFree(kids);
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
    alarm(150);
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

    printf("MARCO_PROBE_STEP decorated\n");
    fflush(stdout);
    {
        int tx = 0, ty = 0, cx = 0, cy = 0;
        int tbh = 0;
        int left_dark = 0, mid_dark = 0, right_dark = 0, total = 0;
        int light = 0;
        geometry_of(dpy, frame, &fw, &fh);
        XTranslateCoordinates(dpy, frame, root, 0, 0, &tx, &ty, &(Window){0});
        XTranslateCoordinates(dpy, app, root, 0, 0, &cx, &cy, &(Window){0});
        tbh = cy - ty;
        ok = (tbh >= 18 && fw >= aw + 8);
        snprintf(detail, sizeof(detail), "frame=%dx%d title_h=%d", fw, fh, tbh);
        report("TITLEBAR_DECORATION", ok, detail);

        light = count_light_pixels(dpy, root, tx + 110, ty + 12, 180, 26);
        {
            int area = 180 * 26;
            ok = (light * 2 >= area);
            snprintf(detail, sizeof(detail), "light=%d area=%d x=%d y=%d",
                     light, area, tx, ty);
            report("TITLEBAR_MENTA_GRADIENT", ok, detail);
        }

        {
            int x_right = tx + fw - 1;
            int band_y = ty + 3;
            int band_h = tbh - 4;
            left_dark = count_dark_pixels(dpy, root, x_right - 72, band_y, 24, band_h, &total);
            mid_dark = count_dark_pixels(dpy, root, x_right - 48, band_y, 24, band_h, &total);
            right_dark = count_dark_pixels(dpy, root, x_right - 24, band_y, 24, band_h, &total);
            ok = (left_dark >= 8 && mid_dark >= 8 && right_dark >= 8);
            snprintf(detail, sizeof(detail), "min=%d max=%d close=%d",
                     left_dark, mid_dark, right_dark);
            report("TITLEBAR_BUTTONS", ok, detail);
        }
        usleep(2500000);
    }

    printf("MARCO_PROBE_STEP maximize\n");
    fflush(stdout);
    {
        XWindowAttributes ra;
        int sw = 800, sh = 600;
        int pre_fw = 0, pre_fh = 0;
        if (XGetWindowAttributes(dpy, root, &ra)) {
            sw = ra.width;
            sh = ra.height;
        }
        geometry_of(dpy, frame, &pre_fw, &pre_fh);
        send_net_wm_state(dpy, app, 1);
        ok = 0;
        for (int i = 0; i < 48; i++) {
            usleep(250000);
            XSync(dpy, False);
            geometry_of(dpy, frame, &fw, &fh);
            XTranslateCoordinates(dpy, frame, root, 0, 0, &fx, &fy, &(Window){0});
            if (fw >= sw - 4 && fh >= sh - 80 && fx <= 2 && fy <= 2) {
                ok = 1;
                break;
            }
        }
        snprintf(detail, sizeof(detail), "screen=%dx%d frame=%dx%d at %d,%d",
                 sw, sh, fw, fh, fx, fy);
        report("MAXIMIZE", ok, detail);
        printf("MARCO_PROBE_STEP maximized\n");
        fflush(stdout);
        usleep(2500000);
        send_net_wm_state(dpy, app, 0);
        ok = 0;
        for (int i = 0; i < 48; i++) {
            usleep(250000);
            XSync(dpy, False);
            geometry_of(dpy, frame, &fw, &fh);
            if (fw == pre_fw && fh == pre_fh) {
                ok = 1;
                break;
            }
        }
        snprintf(detail, sizeof(detail), "restored=%dx%d expected=%dx%d", fw, fh,
                 pre_fw, pre_fh);
        report("RESTORE_MAX", ok, detail);
        printf("MARCO_PROBE_STEP restored\n");
        fflush(stdout);
        usleep(1500000);
    }

    printf("MARCO_PROBE_STEP alt-tab\n");
    fflush(stdout);
    {
        Window second = 0;
        Window second_frame = 0;
        Window popup = 0;
        int px = 0, py = 0, pw = 0, ph = 0;

        second = XCreateSimpleWindow(dpy, root, 120, 110, 260, 170, 0, 0, 0x3050a0);
        XStoreName(dpy, second, "ReUnix Switch Probe");
        XSelectInput(dpy, second,
                     StructureNotifyMask | ExposureMask | KeyPressMask);
        XMapWindow(dpy, second);
        XSync(dpy, False);
        for (int i = 0; i < 60; i++) {
            Window qroot = 0, qparent = 0, *kids = NULL;
            unsigned int nkids = 0;
            usleep(150000);
            XSync(dpy, False);
            if (XQueryTree(dpy, second, &qroot, &qparent, &kids, &nkids) &&
                kids != NULL)
                XFree(kids);
            if (qparent != 0 && qparent != root) {
                second_frame = qparent;
                break;
            }
        }
        for (int i = 0; i < 20; i++) {
            usleep(150000);
            XSync(dpy, False);
            if (focus_on(dpy, second, second_frame))
                break;
        }
        if (!focus_on(dpy, second, second_frame)) {
            request_active_window(dpy, second);
            for (int i = 0; i < 40; i++) {
                usleep(150000);
                XSync(dpy, False);
                if (focus_on(dpy, second, second_frame))
                    break;
            }
        }
        ok = (second_frame != 0 && focus_on(dpy, second, second_frame));
        snprintf(detail, sizeof(detail), "frame=0x%lx focused=%d", second_frame, ok);
        report("SECOND_WINDOW_FOCUS", ok, detail);
        ok = prop_contains(dpy, root, "_NET_CLIENT_LIST", second) &&
             prop_contains(dpy, root, "_NET_CLIENT_LIST", app);
        snprintf(detail, sizeof(detail), "app=0x%lx second=0x%lx in _NET_CLIENT_LIST",
                 (unsigned long)app, (unsigned long)second);
        report("CLIENT_LIST", ok, detail);

        printf("MARCO_PROBE_ALT_START\n");
        fflush(stdout);
        usleep(1800000);
        {
            int alt_seen = 0, tab_seen = 0;
            while (XPending(dpy) > 0) {
                XEvent kev;
                XNextEvent(dpy, &kev);
                if (kev.type == KeyPress) {
                    if (kev.xkey.keycode == 64)
                        alt_seen++;
                    if (kev.xkey.keycode == 23)
                        tab_seen++;
                }
            }
            snprintf(detail, sizeof(detail), "alt=%d tab=%d", alt_seen, tab_seen);
            report("KEY_DELIVERY", alt_seen >= 1, detail);
        }
        for (int i = 0; i < 40 && popup == 0; i++) {
            popup = find_popup(dpy, root, app, frame, second, second_frame,
                               &px, &py, &pw, &ph);
            if (popup == 0)
                usleep(100000);
        }
        ok = (popup != 0);
        if (!ok)
            dump_popups(dpy, root, app, frame, second, second_frame);
        snprintf(detail, sizeof(detail), "popup=0x%lx geom=%dx%d+%d+%d",
                 (unsigned long)popup, pw, ph, px, py);
        report("ALT_TAB_SWITCHER", ok, detail);
        printf("MARCO_PROBE_STEP switcher\n");
        fflush(stdout);
        usleep(2500000);
        printf("MARCO_PROBE_STEP switchnow\n");
        fflush(stdout);
        for (int i = 0; i < 90; i++) {
            usleep(150000);
            XSync(dpy, False);
            popup = find_popup(dpy, root, app, frame, second, second_frame,
                               &px, &py, &pw, &ph);
            if (popup == 0 && focus_on(dpy, app, frame))
                break;
        }
        ok = focus_on(dpy, app, frame);
        snprintf(detail, sizeof(detail), "focus_app=%d popup_gone=%d", ok, popup == 0);
        report("ALT_TAB_SWITCH", ok, detail);
        XDestroyWindow(dpy, second);
        XSync(dpy, False);
        usleep(400000);
    }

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
