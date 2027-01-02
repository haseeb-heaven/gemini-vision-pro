/* ReUnix project code; not part of original AT&T Unix.
 * Click the MATE panel menu-bar Applications entry from inside the guest:
 * warp the pointer to the target coordinates, find the leaf X window under
 * it and send a ButtonPress/ButtonRelease pair to that window. */
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static Window leaf_at(Display *d, Window win, int x, int y, int *lx, int *ly)
{
    for (;;) {
        Window root, parent, *kids = NULL;
        unsigned int n = 0, i;
        Window found = 0;
        int fx = x, fy = y;

        if (!XQueryTree(d, win, &root, &parent, &kids, &n))
            break;
        for (i = 0; i < n; i++) {
            XWindowAttributes wa;
            int tx = 0, ty = 0;
            if (!XGetWindowAttributes(d, kids[i], &wa))
                continue;
            if (wa.map_state != IsViewable)
                continue;
            if (!XTranslateCoordinates(d, win, kids[i], x, y, &tx, &ty, &found))
                continue;
            if (tx >= 0 && ty >= 0 && tx < wa.width && ty < wa.height) {
                found = kids[i];
                fx = tx;
                fy = ty;
                break;
            }
        }
        if (kids)
            XFree(kids);
        if (!found)
            break;
        win = found;
        x = fx;
        y = fy;
    }
    *lx = x;
    *ly = y;
    return win;
}

int main(int argc, char **argv)
{
    Display *d;
    Window root;
    Window target;
    XEvent ev;
    int x = 30, y = 1064;
    int lx = 0, ly = 0;

    if (argc > 2) {
        x = atoi(argv[1]);
        y = atoi(argv[2]);
    }
    d = XOpenDisplay(NULL);
    if (d == NULL) {
        printf("REUNIX_CLICK_FAIL open-display\n");
        return 1;
    }
    root = DefaultRootWindow(d);
    XWarpPointer(d, None, root, 0, 0, 0, 0, x, y);
    XSync(d, False);
    target = leaf_at(d, root, x, y, &lx, &ly);
    printf("REUNIX_CLICK_TARGET 0x%lx x=%d y=%d local_x=%d local_y=%d\n",
           (unsigned long)target, x, y, lx, ly);
    fflush(stdout);
    memset(&ev, 0, sizeof(ev));
    ev.xbutton.type = ButtonPress;
    ev.xbutton.display = d;
    ev.xbutton.window = target;
    ev.xbutton.root = root;
    ev.xbutton.subwindow = None;
    ev.xbutton.time = CurrentTime;
    ev.xbutton.x = lx;
    ev.xbutton.y = ly;
    ev.xbutton.x_root = x;
    ev.xbutton.y_root = y;
    ev.xbutton.state = 0;
    ev.xbutton.button = Button1;
    ev.xbutton.same_screen = True;
    XSendEvent(d, target, True, ButtonPressMask, &ev);
    XSync(d, False);
    sleep(1);
    ev.xbutton.type = ButtonRelease;
    XSendEvent(d, target, True, ButtonReleaseMask, &ev);
    XSync(d, False);
    sleep(1);
    XCloseDisplay(d);
    printf("REUNIX_CLICK_SENT\n");
    return 0;
}
