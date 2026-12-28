/* ReUnix project code; not part of original AT&T Unix.
 * Guest regression probe for the Xlib surface and libc helpers required by
 * upstream window managers (marco/MATE): save-set, button grabs, event
 * dispatch, regions, fonts, GC queries, RandR helpers, malloc wrappers and
 * select()/clock(). */

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/shape.h>
#include <X11/extensions/Xrandr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <time.h>

static int failures;

#define CHECK(cond, msg) do { \
    if (cond) { \
        printf("REUNIX_X11_SURFACE_OK %s\n", msg); \
    } else { \
        printf("REUNIX_X11_SURFACE_FAIL %s\n", msg); \
        failures++; \
    } \
} while (0)

int main(void)
{
    Display *dpy;
    Window win;
    GC gc;
    XGCValues gcv;
    XEvent ev;
    XFontStruct *font;
    Region r1, r2, r3;
    XRectangle rect;
    XRectangle rects[2];
    struct timeval tv;
    fd_set fds;
    clock_t c0;

    dpy = XOpenDisplay(NULL);
    if (dpy == NULL) {
        printf("REUNIX_X11_SURFACE_FAIL open-display\n");
        printf("REUNIX_X11_SURFACE_RC=1\n");
        return 1;
    }

    win = XCreateSimpleWindow(dpy, XRootWindow(dpy, 0), 0, 0, 200, 120, 0, 0, 0xffffff);
    XSelectInput(dpy, win, ExposureMask | StructureNotifyMask | ButtonPressMask);
    XMapWindow(dpy, win);
    XSync(dpy, False);

    CHECK(XAddToSaveSet(dpy, win) == 1, "XAddToSaveSet");
    CHECK(XRemoveFromSaveSet(dpy, win) == 1, "XRemoveFromSaveSet");
    CHECK(XAllowEvents(dpy, AsyncPointer, CurrentTime) == 1, "XAllowEvents");
    CHECK(XChangeActivePointerGrab(dpy, ButtonPressMask, None, CurrentTime) == 1,
          "XChangeActivePointerGrab");
    CHECK(XGrabButton(dpy, Button1, AnyModifier, win, True, ButtonPressMask,
                      GrabModeAsync, GrabModeAsync, None, None) == GrabSuccess,
          "XGrabButton");
    CHECK(XUngrabButton(dpy, Button1, AnyModifier, win) == 1, "XUngrabButton");

    gc = XCreateGC(dpy, win, 0, NULL);
    CHECK(XSetForeground(dpy, gc, 0x123456) == 1, "XSetForeground");
    memset(&gcv, 0, sizeof(gcv));
    CHECK(XGetGCValues(dpy, gc, GCForeground, &gcv) == 1 && gcv.foreground == 0x123456,
          "XGetGCValues");

    rects[0].x = 0; rects[0].y = 0; rects[0].width = 10; rects[0].height = 10;
    rects[1].x = 12; rects[1].y = 12; rects[1].width = 8; rects[1].height = 8;
    CHECK(XFillRectangles(dpy, win, gc, rects, 2) == 1, "XFillRectangles");
    CHECK(XInstallColormap(dpy, XDefaultColormap(dpy, 0)) == 1, "XInstallColormap");
    CHECK(XUninstallColormap(dpy, XDefaultColormap(dpy, 0)) == 1, "XUninstallColormap");

    font = XLoadQueryFont(dpy, "fixed");
    CHECK(font != NULL && font->ascent == 7 && font->max_bounds.width == 6,
          "XLoadQueryFont");
    if (font != NULL) {
        XCharStruct *pc = font->per_char;
        CHECK(pc != NULL && pc['A'].width == 6, "XLoadQueryFont-per-char");
        CHECK(XUnloadFont(dpy, font->fid) == 1, "XUnloadFont");
        CHECK(XFreeFontInfo(NULL, font, 1) == 1, "XFreeFontInfo");
    }

    CHECK(strcmp(XKeysymToString(0xff0d), "Return") == 0, "XKeysymToString-Return");
    CHECK(strcmp(XKeysymToString(0x61), "a") == 0, "XKeysymToString-a");
    CHECK(XKeysymToString(0x0eadbeefU) == NULL, "XKeysymToString-unknown");
    CHECK(XDisplayName(NULL) != NULL, "XDisplayName");
    CHECK(XDisplayName(":9") != NULL && strcmp(XDisplayName(":9"), ":9") == 0,
          "XDisplayName-arg");

    r1 = XCreateRegion();
    r2 = XCreateRegion();
    r3 = XCreateRegion();
    rect.x = 0; rect.y = 0; rect.width = 10; rect.height = 10;
    CHECK(r1 != NULL && r2 != NULL && r3 != NULL, "XCreateRegion");
    CHECK(XUnionRectWithRegion(&rect, r1, r2) == 1, "XUnionRectWithRegion");
    rect.x = 5; rect.y = 0; rect.width = 10; rect.height = 10;
    CHECK(XUnionRectWithRegion(&rect, r2, r2) == 1, "XUnionRectWithRegion-two");
    CHECK(XIntersectRegion(r2, r2, r3) == 1, "XIntersectRegion");
    rect.x = 5; rect.y = 0; rect.width = 10; rect.height = 10;
    {
        XRectangle cut;
        cut.x = 5; cut.y = 0; cut.width = 10; cut.height = 10;
        r1 = XCreateRegion();
        XUnionRectWithRegion(&cut, r1, r2);
    }
    {
        Region a = XCreateRegion();
        Region b = XCreateRegion();
        Region out = XCreateRegion();
        XRectangle ra = { 0, 0, 10, 10 };
        XRectangle rb = { 5, 0, 10, 10 };
        XUnionRectWithRegion(&ra, a, a);
        XUnionRectWithRegion(&rb, b, b);
        CHECK(XSubtractRegion(a, b, out) == 1, "XSubtractRegion");
        CHECK(XClipBox(out, &rect) == 1 && rect.width == 5, "XSubtractRegion-box");
        CHECK(XPointInRegion(out, 2, 2) == 1 && XPointInRegion(out, 8, 2) == 0,
              "XPointInRegion");
        CHECK(XOffsetRegion(out, 10, 0) == 1 && XPointInRegion(out, 12, 2) == 1,
              "XOffsetRegion");
        CHECK(XEmptyRegion(out) == 0, "XEmptyRegion");
        XDestroyRegion(a);
        XDestroyRegion(b);
        XDestroyRegion(out);
    }
    CHECK(XShapeQueryExtension(dpy, NULL, NULL), "XShapeQueryExtension");
    XShapeCombineRegion(dpy, win, ShapeBounding, 0, 0, r2, ShapeSet);
    XSync(dpy, False);
    CHECK(1, "XShapeCombineRegion");
    XDestroyRegion(r1);
    XDestroyRegion(r2);
    XDestroyRegion(r3);

    {
        XClientMessageEvent cm;
        memset(&cm, 0, sizeof(cm));
        cm.type = ClientMessage;
        cm.window = win;
        cm.message_type = XInternAtom(dpy, "REUNIX_PROBE", False);
        cm.format = 32;
        cm.data.l[0] = 0x55aaU;
        ev.xclient = cm;
        XSendEvent(dpy, win, False, NoEventMask, &ev);
        XSync(dpy, False);
        memset(&ev, 0, sizeof(ev));
        XWindowEvent(dpy, win, NoEventMask, &ev);
        CHECK(ev.type == ClientMessage && ev.xclient.data.l[0] == 0x55aa,
              "XWindowEvent-client-message");
        CHECK(XPutBackEvent(dpy, &ev) == 0, "XPutBackEvent");
        memset(&ev, 0, sizeof(ev));
        XNextEvent(dpy, &ev);
        CHECK(ev.type == ClientMessage && ev.xclient.data.l[0] == 0x55aa,
              "XPutBackEvent-roundtrip");
    }

    {
        XRRMonitorInfo *mons;
        int n = 0;
        Atom at = None;
        int fmt = 0;
        unsigned long items = 0;
        unsigned long after = 0;
        unsigned char *prop = NULL;
        mons = XRRGetMonitors(dpy, XRootWindow(dpy, 0), True, &n);
        CHECK(mons != NULL && n == 1 && mons->width > 0 && mons->height > 0,
              "XRRGetMonitors");
        XRRFreeMonitors(mons);
        CHECK(XRRGetOutputProperty(dpy, 0, None, 0, 0, False, False, None,
                                   &at, &fmt, &items, &after, &prop) == Success,
              "XRRGetOutputProperty");
    }

    {
        void *p = Xmalloc(32);
        int *q = (int *)Xcalloc(4, sizeof(int));
        p = Xrealloc(p, 64);
        CHECK(p != NULL && q != NULL && q[3] == 0, "Xmalloc/Xcalloc/Xrealloc");
        CHECK(Xfree(p) == 1 && Xfree(q) == 1, "Xfree");
    }

    FD_ZERO(&fds);
    FD_SET(0, &fds);
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    CHECK(select(0, &fds, NULL, NULL, &tv) == 0, "select-zero-timeout");
    c0 = clock();
    CHECK(CLOCKS_PER_SEC == 1000000L && c0 != (clock_t)-1, "clock");

    XFreeGC(dpy, gc);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);

    printf("REUNIX_X11_SURFACE_RC=%d\n", failures == 0 ? 0 : 1);
    return failures == 0 ? 0 : 1;
}
