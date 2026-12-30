/* ReUnix project code; not part of original Research Unix V7. */
#include <unistd.h>
#include <X11/Xlib.h>

int main(void)
{
    Display *display = XOpenDisplay((char *)0);

    if (display == (Display *)0) {
        return 1;
    }
    for (;;) {
        pause();
    }
}
