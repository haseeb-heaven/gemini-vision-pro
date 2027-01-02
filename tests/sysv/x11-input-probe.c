/* ReUnix project code; not part of original AT&T Unix.
 * Small Xlib client used by run-svr4-x11-input.sh to prove that PS/2 mouse
 * and keyboard input reach a focused X11 client in the UnixWare 1.0 guest. */

#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static Display *dpy;
static Window win_a;
static Window win_b;
static GC gc_a;
static GC gc_b;
static int menu_open;
static char typed[64];
static int typed_len;

static void draw_a(void)
{
    XClearWindow(dpy, win_a);
    XFillRectangle(dpy, win_a, gc_a, 10, 10, 70, 24);
    XDrawString(dpy, win_a, gc_a, 18, 27, "Menu", 4);
    XDrawString(dpy, win_a, gc_a, 10, 60, "Window A", 8);
    if (menu_open) {
        XFillRectangle(dpy, win_a, gc_a, 10, 34, 110, 36);
        XDrawString(dpy, win_a, gc_a, 18, 56, "Open", 4);
    }
}

static void draw_b(void)
{
    XClearWindow(dpy, win_b);
    XDrawString(dpy, win_b, gc_b, 10, 24, "Window B focused", 16);
    if (typed_len > 0)
        XDrawString(dpy, win_b, gc_b, 10, 50, typed, typed_len);
}

static void report_pointer(void)
{
    Window root = 0, child = 0;
    int rx = 0, ry = 0, wx = 0, wy = 0;
    unsigned int mask = 0;
    XQueryPointer(dpy, DefaultRootWindow(dpy), &root, &child, &rx, &ry,
                  &wx, &wy, &mask);
    printf("INPUT_PROBE_POINTER x=%d y=%d mask=0x%x\n", rx, ry, mask);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    XEvent ev;
    int screen;
    Window root;

    dpy = XOpenDisplay(NULL);
    if (dpy == NULL) {
        printf("INPUT_PROBE_FAIL open-display\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "--query") == 0) {
        Window qr = 0, qc = 0;
        int rx = 0, ry = 0, wx = 0, wy = 0;
        unsigned int qm = 0;
        XQueryPointer(dpy, DefaultRootWindow(dpy), &qr, &qc, &rx, &ry,
                      &wx, &wy, &qm);
        printf("INPUT_PROBE_QUERY x=%d y=%d mask=0x%x\n", rx, ry, qm);
        return 0;
    }
    screen = DefaultScreen(dpy);
    root = RootWindow(dpy, screen);
    win_a = XCreateSimpleWindow(dpy, root, 80, 60, 320, 180, 1,
                                BlackPixel(dpy, screen), WhitePixel(dpy, screen));
    win_b = XCreateSimpleWindow(dpy, root, 420, 60, 320, 180, 1,
                                BlackPixel(dpy, screen), WhitePixel(dpy, screen));
    XStoreName(dpy, win_a, "Input A");
    XStoreName(dpy, win_b, "Input B");
    XSelectInput(dpy, win_a, ExposureMask | ButtonPressMask | ButtonReleaseMask |
                 KeyPressMask | KeyReleaseMask | PointerMotionMask |
                 FocusChangeMask | StructureNotifyMask | EnterWindowMask);
    XSelectInput(dpy, win_b, ExposureMask | ButtonPressMask | ButtonReleaseMask |
                 KeyPressMask | KeyReleaseMask | PointerMotionMask |
                 FocusChangeMask | StructureNotifyMask | EnterWindowMask);
    gc_a = XCreateGC(dpy, win_a, 0, NULL);
    gc_b = XCreateGC(dpy, win_b, 0, NULL);
    if (getenv("REUNIX_PROBE_FIXED") != NULL) {
        XSetWindowAttributes swa;
        swa.override_redirect = True;
        XChangeWindowAttributes(dpy, win_a, CWOverrideRedirect, &swa);
        XChangeWindowAttributes(dpy, win_b, CWOverrideRedirect, &swa);
        XMoveWindow(dpy, win_a, 60, 500);
        XMoveWindow(dpy, win_b, 450, 500);
    }
    XMapWindow(dpy, win_a);
    XMapWindow(dpy, win_b);
    XFlush(dpy);
    printf("INPUT_PROBE_READY a=0x%lx b=0x%lx\n",
           (unsigned long)win_a, (unsigned long)win_b);
    fflush(stdout);
    XSetInputFocus(dpy, win_a, RevertToParent, CurrentTime);
    XFlush(dpy);
    for (;;) {
        XNextEvent(dpy, &ev);
        switch (ev.type) {
        case Expose:
            if (ev.xexpose.count == 0) {
                if (ev.xexpose.window == win_a)
                    draw_a();
                else if (ev.xexpose.window == win_b)
                    draw_b();
            }
            break;
        case FocusIn:
            printf("INPUT_PROBE_FOCUS_IN win=%s\n",
                   ev.xfocus.window == win_a ? "A" :
                   (ev.xfocus.window == win_b ? "B" : "other"));
            fflush(stdout);
            break;
        case FocusOut:
            printf("INPUT_PROBE_FOCUS_OUT win=%s\n",
                   ev.xfocus.window == win_a ? "A" :
                   (ev.xfocus.window == win_b ? "B" : "other"));
            fflush(stdout);
            break;
        case ButtonPress: {
            const char *wn = ev.xbutton.window == win_a ? "A" :
                             (ev.xbutton.window == win_b ? "B" : "other");
            report_pointer();
            if (ev.xbutton.window == win_a) {
                if (ev.xbutton.x >= 10 && ev.xbutton.x < 80 &&
                    ev.xbutton.y >= 10 && ev.xbutton.y < 34) {
                    menu_open = !menu_open;
                    printf("INPUT_PROBE_MENU_OPEN win=A\n");
                    draw_a();
                } else if (menu_open && ev.xbutton.x >= 10 &&
                           ev.xbutton.x < 120 && ev.xbutton.y >= 34 &&
                           ev.xbutton.y < 70) {
                    menu_open = 0;
                    printf("INPUT_PROBE_MENU_ITEM win=A\n");
                    draw_a();
                }
            } else if (ev.xbutton.window == win_b) {
                printf("INPUT_PROBE_ACTIVATE win=B\n");
            }
            printf("INPUT_PROBE_BUTTON win=%s x=%d y=%d button=%u\n",
                   wn, ev.xbutton.x, ev.xbutton.y, ev.xbutton.button);
            fflush(stdout);
            break;
        }
        case KeyPress: {
            char buf[16];
            KeySym ks = 0;
            int n;
            const char *wn = ev.xkey.window == win_a ? "A" :
                             (ev.xkey.window == win_b ? "B" : "other");
            memset(buf, 0, sizeof(buf));
            n = XLookupString(&ev.xkey, buf, sizeof(buf) - 1, &ks, NULL);
            report_pointer();
            if (ev.xkey.window == win_b && n > 0 && buf[0] >= 32 &&
                buf[0] < 127 && typed_len < (int)sizeof(typed) - 1) {
                typed[typed_len++] = buf[0];
                typed[typed_len] = '\0';
                draw_b();
            }
            printf("INPUT_PROBE_KEY win=%s code=%u sym=0x%lx ascii=%d ch=%c\n",
                   wn, ev.xkey.keycode, (unsigned long)ks, n,
                   (n > 0 && buf[0] >= 32 && buf[0] < 127) ? buf[0] : '.');
            fflush(stdout);
            break;
        }
        case KeyRelease:
            printf("INPUT_PROBE_KEY_UP win=%s code=%u\n",
                   ev.xkey.window == win_a ? "A" :
                   (ev.xkey.window == win_b ? "B" : "other"),
                   ev.xkey.keycode);
            fflush(stdout);
            break;
        case MotionNotify:
            printf("INPUT_PROBE_MOTION win=%s x=%d y=%d\n",
                   ev.xmotion.window == win_a ? "A" :
                   (ev.xmotion.window == win_b ? "B" : "other"),
                   ev.xmotion.x, ev.xmotion.y);
            fflush(stdout);
            break;
        default:
            break;
        }
    }
    return 0;
}
