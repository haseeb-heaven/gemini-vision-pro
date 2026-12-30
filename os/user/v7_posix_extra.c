/* ReUnix project code; not part of original Research Unix V7. */
/* Additional POSIX/C library functions required by upstream GLib and GTK
   sources; implemented in C11 over the ReUnix syscall layer. */

#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include <locale.h>
#include <langinfo.h>
#include "reunix_l10n.h"
#include <pwd.h>
#include <grp.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <netinet/in.h>
#include <mntent.h>
#include <arpa/nameser.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <poll.h>
#include <netdb.h>
#include "v7_sys.h"
#include "reunix_dns_wire.h"

void abort(void)
{
    _exit(134);
}

double atof(const char *text)
{
    return strtod(text, NULL);
}

long atol(const char *text)
{
    return strtol(text, NULL, 10);
}

double strtod(const char *text, char **end_pointer)
{
    const char *cursor = text;
    double value = 0.0;
    double fraction = 0.0;
    double divisor = 1.0;
    int exponent = 0;
    int sign = 1;
    int seen_digit = 0;

    while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' || *cursor == '\r')
        cursor++;
    if (*cursor == '-') {
        sign = -1;
        cursor++;
    } else if (*cursor == '+') {
        cursor++;
    }
    while (*cursor >= '0' && *cursor <= '9') {
        value = value * 10.0 + (double)(*cursor - '0');
        cursor++;
        seen_digit = 1;
    }
    if (*cursor == '.') {
        cursor++;
        while (*cursor >= '0' && *cursor <= '9') {
            divisor *= 10.0;
            fraction += (double)(*cursor - '0') / divisor;
            seen_digit = 1;
            cursor++;
        }
    }
    value += fraction;
    if (*cursor == 'e' || *cursor == 'E') {
        const char *saved = cursor;
        int exp_sign = 1;
        cursor++;
        if (*cursor == '-') {
            exp_sign = -1;
            cursor++;
        } else if (*cursor == '+') {
            cursor++;
        }
        if (*cursor < '0' || *cursor > '9') {
            cursor = saved;
        } else {
            while (*cursor >= '0' && *cursor <= '9') {
                exponent = exponent * 10 + (*cursor - '0');
                cursor++;
            }
            exponent *= exp_sign;
        }
        while (exponent > 0) {
            value *= 10.0;
            exponent--;
        }
        while (exponent < 0) {
            value /= 10.0;
            exponent++;
        }
    }
    if (end_pointer != NULL)
        *end_pointer = (char *)(seen_digit ? cursor : text);
    return sign * value;
}

void *bsearch(const void *key, const void *base, size_t count, size_t size,
              int (*compare)(const void *, const void *))
{
    size_t low = 0;
    size_t high = count;

    while (low < high) {
        size_t middle = low + (high - low) / 2;
        const void *element = (const char *)base + middle * size;
        int order = compare(key, element);
        if (order == 0)
            return (void *)element;
        if (order < 0)
            high = middle;
        else
            low = middle + 1;
    }
    return NULL;
}

size_t strspn(const char *text, const char *accept)
{
    size_t count = 0;
    while (text[count] != '\0' && strchr(accept, text[count]) != NULL)
        count++;
    return count;
}

size_t strcspn(const char *text, const char *reject)
{
    size_t count = 0;
    while (text[count] != '\0' && strchr(reject, text[count]) == NULL)
        count++;
    return count;
}

char *strpbrk(const char *text, const char *accept)
{
    while (*text != '\0') {
        if (strchr(accept, *text) != NULL)
            return (char *)text;
        text++;
    }
    return NULL;
}

int strcoll(const char *left, const char *right)
{
    return strcmp(left, right);
}

size_t strxfrm(char *destination, const char *source, size_t count)
{
    size_t length = strlen(source);
    if (count > 0) {
        size_t copy = length < count - 1 ? length : count - 1;
        memcpy(destination, source, copy);
        destination[copy] = '\0';
    }
    return length;
}

char *strtok_r(char *text, const char *delimiters, char **state)
{
    char *start;
    char *end;

    if (text == NULL)
        text = *state;
    if (text == NULL)
        return NULL;
    start = text + strspn(text, delimiters);
    if (*start == '\0') {
        *state = NULL;
        return NULL;
    }
    end = start + strcspn(start, delimiters);
    if (*end == '\0') {
        *state = NULL;
    } else {
        *end = '\0';
        *state = end + 1;
    }
    return start;
}

char *strtok(char *text, const char *delimiters)
{
    static char *state;
    return strtok_r(text, delimiters, &state);
}

int isatty(int fd)
{
    int descriptor = fd;
    struct v7_winsize size;
    if (v7_ioctl(descriptor, 0x5413, &size) == 0)
        return 1;
    return 0;
}

int fileno(FILE *stream)
{
    return stream != NULL ? stream->fd : -1;
}

void perror(const char *prefix)
{
    int error_number = errno;
    if (prefix != NULL && *prefix != '\0')
        fprintf(stderr, "%s: %s\n", prefix, strerror(error_number));
    else
        fprintf(stderr, "%s\n", strerror(error_number));
}

int execv(const char *path, char *const argv[])
{
    extern char **environ;
    return execve(path, argv, environ);
}

int execvp(const char *file, char *const argv[])
{
    if (strchr(file, '/') != NULL)
        return execv(file, argv);
    return -1;
}

int execl(const char *path, const char *arg, ...)
{
    char *argv[64];
    va_list args;
    const char *value;
    int i = 0;

    argv[i++] = (char *)arg;
    va_start(args, arg);
    while (arg != NULL && i < 63) {
        value = va_arg(args, const char *);
        argv[i++] = (char *)value;
        if (value == NULL)
            break;
    }
    va_end(args);
    argv[i < 64 ? i : 63] = NULL;
    return execv(path, argv);
}

int execlp(const char *file, const char *arg, ...)
{
    char *argv[64];
    va_list args;
    const char *value;
    int i = 0;

    argv[i++] = (char *)arg;
    va_start(args, arg);
    while (arg != NULL && i < 63) {
        value = va_arg(args, const char *);
        argv[i++] = (char *)value;
        if (value == NULL)
            break;
    }
    va_end(args);
    argv[i < 64 ? i : 63] = NULL;
    return execvp(file, argv);
}

FILE *popen(const char *command, const char *type)
{
    int fds[2];
    int pid;
    FILE *stream;

    if (command == NULL || type == NULL || type[0] != 'r') {
        errno = EINVAL;
        return NULL;
    }
    if (pipe(fds) < 0)
        return NULL;
    pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        return NULL;
    }
    if (pid == 0) {
        close(fds[0]);
        if (dup2(fds[1], 1) < 0)
            _exit(127);
        close(fds[1]);
        execl("/bin/sh", "sh", "-c", command, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    stream = (FILE *)malloc(sizeof(FILE));
    if (stream == NULL) {
        close(fds[0]);
        return NULL;
    }
    stream->fd = fds[0];
    stream->error = 0;
    stream->eof = 0;
    stream->unget = -1;
    return stream;
}

int pclose(FILE *stream)
{
    int status;

    if (stream == NULL)
        return -1;
    fclose(stream);
    if (waitpid(-1, &status, 0) < 0)
        return -1;
    return status;
}

unsigned int sleep(unsigned int seconds)
{
    struct timespec request;
    request.tv_sec = (time_t)seconds;
    request.tv_nsec = 0;
    nanosleep(&request, NULL);
    return 0;
}

int usleep(unsigned int microseconds)
{
    struct timespec request;
    request.tv_sec = (time_t)(microseconds / 1000000U);
    request.tv_nsec = (int32_t)((microseconds % 1000000U) * 1000U);
    nanosleep(&request, NULL);
    return 0;
}

long sysconf(int name)
{
    switch (name) {
    case 30: /* _SC_PAGESIZE */
        return 4096;
    case 84: /* _SC_NPROCESSORS_ONLN */
        return 1;
    case 0: /* _SC_ARG_MAX */
        return 4096;
    case 4: /* _SC_OPEN_MAX */
        return 64;
    default:
        errno = EINVAL;
        return -1;
    }
}

int getpagesize(void)
{
    return 4096;
}

int gethostname(char *name, size_t length)
{
    if (length > 0) {
        strncpy(name, "reunix", length - 1);
        name[length - 1] = '\0';
    }
    return 0;
}

static size_t v7_append(char *output, size_t capacity, size_t used, const char *text)
{
    while (*text != '\0' && used + 1 < capacity)
        output[used++] = *text++;
    output[used] = '\0';
    return used;
}

static size_t v7_append_number(char *output, size_t capacity, size_t used, int value, int width, char pad)
{
    char digits[16];
    int count = 0;
    unsigned int magnitude = value < 0 ? (unsigned int)(-value) : (unsigned int)value;

    if (value < 0 && used + 1 < capacity)
        output[used++] = '-';
    do {
        digits[count++] = (char)('0' + (magnitude % 10U));
        magnitude /= 10U;
    } while (magnitude > 0 && count < 12);
    while (count < width && used + 1 < capacity) {
        output[used++] = pad;
        width--;
    }
    while (count > 0 && used + 1 < capacity)
        output[used++] = digits[--count];
    output[used] = '\0';
    return used;
}

size_t strftime(char *output, size_t capacity, const char *format, const struct tm *tm_pointer)
{
    size_t used = 0;

    if (capacity == 0)
        return 0;
    output[0] = '\0';
    for (const char *cursor = format; *cursor != '\0'; cursor++) {
        if (*cursor != '%') {
            if (used + 1 < capacity) {
                output[used++] = *cursor;
                output[used] = '\0';
            }
            continue;
        }
        cursor++;
        switch (*cursor) {
        case 'Y': used = v7_append_number(output, capacity, used, tm_pointer->tm_year + 1900, 0, '0'); break;
        case 'y': used = v7_append_number(output, capacity, used, (tm_pointer->tm_year + 1900) % 100, 2, '0'); break;
        case 'm': used = v7_append_number(output, capacity, used, tm_pointer->tm_mon + 1, 2, '0'); break;
        case 'd': used = v7_append_number(output, capacity, used, tm_pointer->tm_mday, 2, '0'); break;
        case 'e': used = v7_append_number(output, capacity, used, tm_pointer->tm_mday, 2, ' '); break;
        case 'H': used = v7_append_number(output, capacity, used, tm_pointer->tm_hour, 2, '0'); break;
        case 'I': used = v7_append_number(output, capacity, used,
                                          tm_pointer->tm_hour % 12 == 0 ? 12 : tm_pointer->tm_hour % 12, 2, '0'); break;
        case 'M': used = v7_append_number(output, capacity, used, tm_pointer->tm_min, 2, '0'); break;
        case 'S': used = v7_append_number(output, capacity, used, tm_pointer->tm_sec, 2, '0'); break;
        case 'j': used = v7_append_number(output, capacity, used, tm_pointer->tm_yday + 1, 3, '0'); break;
        case 'w': used = v7_append_number(output, capacity, used, tm_pointer->tm_wday, 0, '0'); break;
        case 'u': used = v7_append_number(output, capacity, used, tm_pointer->tm_wday == 0 ? 7 : tm_pointer->tm_wday, 0, '0'); break;
        case 'a': used = v7_append(output, capacity, used, nl_langinfo(ABDAY_1 + tm_pointer->tm_wday % 7)); break;
        case 'A': used = v7_append(output, capacity, used, nl_langinfo(DAY_1 + tm_pointer->tm_wday % 7)); break;
        case 'b': case 'h': used = v7_append(output, capacity, used, nl_langinfo(ABMON_1 + tm_pointer->tm_mon % 12)); break;
        case 'B': used = v7_append(output, capacity, used, nl_langinfo(MON_1 + tm_pointer->tm_mon % 12)); break;
        case 'p': used = v7_append(output, capacity, used, tm_pointer->tm_hour < 12 ? nl_langinfo(AM_STR) : nl_langinfo(PM_STR)); break;
        case 'Z': used = v7_append(output, capacity, used, "UTC"); break;
        case '%': used = v7_append(output, capacity, used, "%"); break;
        case 'c':
            used = strftime(output + used, capacity - used, nl_langinfo(D_T_FMT), tm_pointer);
            used = strlen(output);
            break;
        case 'x':
            used = strftime(output + used, capacity - used, nl_langinfo(D_FMT), tm_pointer);
            used = strlen(output);
            break;
        case 'X':
            used = strftime(output + used, capacity - used, nl_langinfo(T_FMT), tm_pointer);
            used = strlen(output);
            break;
        default:
            if (used + 1 < capacity) {
                output[used++] = '%';
                output[used++] = *cursor;
                output[used] = '\0';
            }
            break;
        }
    }
    return used;
}

void (*signal(int signal_number, void (*handler)(int)))(int)
{
    if (v7_signal(signal_number, handler == SIG_IGN ? 1 : (handler == SIG_DFL ? 0 :
                   (int)(intptr_t)handler)) < 0)
        return SIG_ERR;
    return SIG_DFL;
}

struct passwd *getpwnam(const char *name)
{
    static struct passwd entry;
    static char name_buffer[64];
    static char home_buffer[64];
    static char shell_buffer[64];
    (void)name;
    strncpy(name_buffer, "root", sizeof(name_buffer) - 1);
    strncpy(home_buffer, "/root", sizeof(home_buffer) - 1);
    strncpy(shell_buffer, "/bin/sh", sizeof(shell_buffer) - 1);
    entry.pw_name = name_buffer;
    entry.pw_passwd = (char *)"";
    entry.pw_uid = 0;
    entry.pw_gid = 0;
    entry.pw_gecos = name_buffer;
    entry.pw_dir = home_buffer;
    entry.pw_shell = shell_buffer;
    return &entry;
}

struct passwd *getpwuid(uid_t uid)
{
    (void)uid;
    return getpwnam("root");
}

int getpwuid_r(uid_t uid, struct passwd *entry, char *buffer, size_t buffer_size, struct passwd **result)
{
    struct passwd *found = getpwuid(uid);
    if (found == NULL || buffer_size < 16) {
        *result = NULL;
        return found == NULL ? ENOENT : ERANGE;
    }
    (void)buffer;
    *entry = *found;
    *result = entry;
    return 0;
}

int uname(struct utsname *name)
{
    if (name == NULL)
        return -1;
    strncpy(name->sysname, "ReUnix", sizeof(name->sysname) - 1);
    name->sysname[sizeof(name->sysname) - 1] = '\0';
    strncpy(name->nodename, "reunix", sizeof(name->nodename) - 1);
    name->nodename[sizeof(name->nodename) - 1] = '\0';
    strncpy(name->release, "7", sizeof(name->release) - 1);
    name->release[sizeof(name->release) - 1] = '\0';
    strncpy(name->version, "Research Unix V7", sizeof(name->version) - 1);
    name->version[sizeof(name->version) - 1] = '\0';
    strncpy(name->machine, "i386", sizeof(name->machine) - 1);
    name->machine[sizeof(name->machine) - 1] = '\0';
    return 0;
}

#include <pthread.h>
#include <assert.h>
#include <ctype.h>
#include <inttypes.h>
#include <utime.h>
#include <dirent.h>
#include "v7_pthread.h"

void __assert_fail(const char *expression, const char *file, int line)
{
    fprintf(stderr, "assertion failed: %s (%s:%d)\n", expression, file, line);
    abort();
}

int isblank(int ch)
{
    return reunix_ctype_test(ch, REUNIX_CT_BLANK);
}

int isxdigit(int ch)
{
    return reunix_ctype_test(ch, REUNIX_CT_XDIGIT);
}

int ispunct(int ch)
{
    return reunix_ctype_test(ch, REUNIX_CT_PUNCT);
}

int iscntrl(int ch)
{
    return reunix_ctype_test(ch, REUNIX_CT_CNTRL);
}

int isgraph(int ch)
{
    return reunix_ctype_test(ch, REUNIX_CT_GRAPH);
}

int isascii(int ch)
{
    return ch >= 0 && ch < 128;
}

int toascii(int ch)
{
    return ch & 0x7F;
}

char *strsignal(int signal_number)
{
    switch (signal_number) {
    case 1: return "Hangup";
    case 2: return "Interrupt";
    case 3: return "Quit";
    case 4: return "Illegal instruction";
    case 6: return "Aborted";
    case 9: return "Killed";
    case 11: return "Segmentation fault";
    case 13: return "Broken pipe";
    case 14: return "Alarm clock";
    case 15: return "Terminated";
    default: return "Unknown signal";
    }
}

char *strerror_r(int error_number, char *buffer, size_t length)
{
    const char *message = strerror(error_number);
    if (buffer != NULL && length > 0) {
        strncpy(buffer, message, length - 1);
        buffer[length - 1] = '\0';
        return buffer;
    }
    return (char *)message;
}

int remove(const char *path)
{
    return unlink(path);
}

FILE *fdopen(int fd, const char *mode)
{
    (void)mode;
    FILE *stream = fopen("/dev/null", "r");
    if (stream != NULL)
        stream->fd = fd;
    return stream;
}

int getc(FILE *stream)
{
    return fgetc(stream);
}

int remove_symbol_placeholder(void);
int fsync(int fd)
{
    (void)fd;
    return 0;
}


int truncate(const char *path, off_t length)
{
    struct stat st;
    char tmpl[] = "/tmp/.trncXXXXXX";
    int tmp = -1;
    int in;
    int out;
    char buf[512];
    off_t remaining;
    char zero = 0;

    if (path == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (length < 0) {
        errno = EINVAL;
        return -1;
    }
    if (stat(path, &st) < 0)
        return -1;
    if (length == st.st_size)
        return 0;
    if (length > st.st_size) {
        out = open(path, O_WRONLY);
        if (out < 0)
            return -1;
        if (lseek(out, length - 1, SEEK_SET) != length - 1) {
            close(out);
            return -1;
        }
        if (write(out, &zero, 1) != 1) {
            close(out);
            return -1;
        }
        close(out);
        return 0;
    }
    in = open(path, O_RDONLY);
    if (in < 0)
        return -1;
    tmp = mkstemp(tmpl);
    if (tmp < 0) {
        close(in);
        return -1;
    }
    remaining = length;
    while (remaining > 0) {
        size_t want = (size_t)(remaining > (off_t)sizeof(buf) ? (off_t)sizeof(buf) : remaining);
        ssize_t n = read(in, buf, want);
        if (n <= 0)
            break;
        if (write(tmp, buf, (size_t)n) != n) {
            close(in);
            close(tmp);
            unlink(tmpl);
            return -1;
        }
        remaining -= n;
    }
    close(in);
    out = creat(path, (mode_t)(st.st_mode & 0777));
    if (out < 0) {
        close(tmp);
        unlink(tmpl);
        return -1;
    }
    lseek(tmp, 0, SEEK_SET);
    for (;;) {
        ssize_t n = read(tmp, buf, sizeof(buf));
        if (n <= 0)
            break;
        if (write(out, buf, (size_t)n) != n) {
            close(out);
            close(tmp);
            unlink(tmpl);
            return -1;
        }
    }
    close(out);
    close(tmp);
    unlink(tmpl);
    return 0;
}

long pathconf(const char *path, int name)
{
    (void)path;
    (void)name;
    return 256;
}

long fpathconf(int fd, int name)
{
    (void)fd;
    (void)name;
    return 256;
}

long long strtoll(const char *text, char **end, int base)
{
    return (long long)strtol(text, end, base);
}

unsigned long long strtoull(const char *text, char **end, int base)
{
    return (unsigned long long)strtoul(text, end, base);
}

int system(const char *command)
{
    (void)command;
    errno = ENOSYS;
    return -1;
}

pid_t gettid(void)
{
    return getpid();
}

char *getlogin(void)
{
    static char name[] = "root";
    return name;
}

pthread_t pthread_self(void)
{
    return v7_thread_self();
}

int pthread_equal(pthread_t left, pthread_t right)
{
    return left == right;
}

int pthread_once(pthread_once_t *once, void (*initializer)(void))
{
    if (once == NULL || initializer == NULL)
        return EINVAL;
    if (__sync_bool_compare_and_swap(once, 0, 1))
        initializer();
    return 0;
}

int pthread_mutex_trylock(pthread_mutex_t *mutex)
{
    if (mutex == NULL)
        return EINVAL;
    if (__sync_bool_compare_and_swap(&mutex->state, 0U, 1U))
        return 0;
    return EBUSY;
}

int pthread_mutexattr_init(pthread_mutexattr_t *attr)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = 0;
    return 0;
}

int pthread_mutexattr_destroy(pthread_mutexattr_t *attr)
{
    (void)attr;
    return 0;
}

int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = type;
    return 0;
}

int pthread_condattr_init(pthread_condattr_t *attr)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = 0;
    return 0;
}

int pthread_condattr_destroy(pthread_condattr_t *attr)
{
    (void)attr;
    return 0;
}

int pthread_condattr_setclock(pthread_condattr_t *attr, int clock_id)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = clock_id;
    return 0;
}

int pthread_condattr_getclock(const pthread_condattr_t *attr, int *clock_id)
{
    if (attr == NULL || clock_id == NULL)
        return EINVAL;
    *clock_id = attr->flags;
    return 0;
}

int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *abstime)
{
    struct timespec now;
    uint32_t observed;

    if (cond == NULL || mutex == NULL)
        return EINVAL;
    observed = cond->seq;
    pthread_mutex_unlock(mutex);
    for (;;) {
        if (clock_gettime(CLOCK_REALTIME, &now) == 0 && abstime != NULL) {
            if (now.tv_sec > abstime->tv_sec ||
                (now.tv_sec == abstime->tv_sec && now.tv_nsec >= abstime->tv_nsec)) {
                pthread_mutex_lock(mutex);
                return 110;
            }
        }
        if (cond->seq != observed)
            break;
        if (v7_thread_multi()) {
            v7_thread_yield();
        } else {
            struct timespec pause;
            pause.tv_sec = 0;
            pause.tv_nsec = 1000000;
            nanosleep(&pause, NULL);
        }
    }
    pthread_mutex_lock(mutex);
    return 0;
}

int pthread_attr_init(pthread_attr_t *attr)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = 0;
    attr->stacksize = 65536;
    return 0;
}

int pthread_attr_destroy(pthread_attr_t *attr)
{
    (void)attr;
    return 0;
}

int pthread_attr_setstacksize(pthread_attr_t *attr, size_t size)
{
    if (attr == NULL)
        return EINVAL;
    attr->stacksize = size;
    return 0;
}

int pthread_attr_getstacksize(const pthread_attr_t *attr, size_t *size)
{
    if (attr == NULL || size == NULL)
        return EINVAL;
    *size = attr->stacksize;
    return 0;
}

int pthread_attr_setdetachstate(pthread_attr_t *attr, int state)
{
    if (attr == NULL)
        return EINVAL;
    attr->flags = state;
    return 0;
}

int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start)(void *), void *arg)
{
    unsigned int stacksize = 0;

    if (attr != NULL && attr->stacksize != 0)
        stacksize = (unsigned int)attr->stacksize;
    return v7_thread_create(thread, start, arg, stacksize);
}

int pthread_join(pthread_t thread, void **result)
{
    return v7_thread_join(thread, result);
}

int pthread_detach(pthread_t thread)
{
    return v7_thread_detach(thread) == 0 ? 0 : ESRCH;
}

int pthread_yield(void)
{
    v7_thread_yield();
    return 0;
}

int sched_yield(void)
{
    v7_thread_yield();
    return 0;
}

void pthread_exit(void *result)
{
    v7_thread_exit(result);
}

int pthread_sigmask(int how, const sigset_t *set, sigset_t *oldset)
{
    return sigprocmask(how, set, oldset);
}

int pthread_setname_np(pthread_t thread, const char *name)
{
    (void)thread;
    (void)name;
    return 0;
}

struct tm *gmtime_r(const time_t *timep, struct tm *result)
{
    struct tm *converted = gmtime(timep);
    if (converted == NULL)
        return NULL;
    *result = *converted;
    return result;
}

struct tm *localtime_r(const time_t *timep, struct tm *result)
{
    struct tm *converted = localtime(timep);
    if (converted == NULL)
        return NULL;
    *result = *converted;
    return result;
}

char *asctime(const struct tm *tm_pointer)
{
    static char buffer[32];
    static const char *const names[7] = { "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" };
    static const char *const months[12] = {
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    };
    snprintf(buffer, sizeof(buffer), "%s %s %2d %02d:%02d:%02d %d",
             names[tm_pointer->tm_wday % 7], months[tm_pointer->tm_mon % 12],
             tm_pointer->tm_mday, tm_pointer->tm_hour, tm_pointer->tm_min,
             tm_pointer->tm_sec, tm_pointer->tm_year + 1900);
    return buffer;
}

char *ctime(const time_t *timep)
{
    return asctime(localtime(timep));
}

double difftime(time_t end, time_t beginning)
{
    return (double)(end - beginning);
}

time_t timegm(struct tm *tm_pointer)
{
    return mktime(tm_pointer);
}

long timezone = 0;
int daylight = 0;
char *tzname[2] = {(char *)"UTC", (char *)"UTC"};

void tzset(void)
{
}

#include <stdint.h>

int posix_memalign(void **pointer, size_t alignment, size_t size)
{
    void *block;

    if (pointer == NULL || alignment == 0 || (alignment & (alignment - 1)) != 0 ||
        alignment % sizeof(void *) != 0)
        return EINVAL;
    block = malloc(size + alignment + sizeof(void *));
    if (block == NULL)
        return ENOMEM;
    {
        uintptr_t address = (uintptr_t)block + sizeof(void *);
        uintptr_t aligned = (address + alignment - 1) & ~(uintptr_t)(alignment - 1);
        ((void **)(aligned))[-1] = block;
        *pointer = (void *)aligned;
    }
    return 0;
}

void *memalign(size_t alignment, size_t size)
{
    void *pointer = NULL;
    if (posix_memalign(&pointer, alignment, size) != 0)
        return NULL;
    return pointer;
}

void *aligned_alloc(size_t alignment, size_t size)
{
    return memalign(alignment, size);
}

int atexit(void (*function)(void))
{
    (void)function;
    return 0;
}

int strcasecmp(const char *left, const char *right)
{
    while (*left != '\0' && *right != '\0') {
        int l = tolower((unsigned char)*left);
        int r = tolower((unsigned char)*right);
        if (l != r)
            return l - r;
        left++;
        right++;
    }
    return tolower((unsigned char)*left) - tolower((unsigned char)*right);
}

int strncasecmp(const char *left, const char *right, size_t count)
{
    while (count > 0 && *left != '\0' && *right != '\0') {
        int l = tolower((unsigned char)*left);
        int r = tolower((unsigned char)*right);
        if (l != r)
            return l - r;
        left++;
        right++;
        count--;
    }
    if (count == 0)
        return 0;
    return tolower((unsigned char)*left) - tolower((unsigned char)*right);
}

#include <fnmatch.h>

static int v7_fnmatch_internal(const char *pattern, const char *text, int flags)
{
    while (*pattern != '\0') {
        if (*pattern == '*') {
            while (*pattern == '*')
                pattern++;
            if (*pattern == '\0')
                return 0;
            while (*text != '\0') {
                if (v7_fnmatch_internal(pattern, text, flags) == 0)
                    return 0;
                text++;
            }
            return FNM_NOMATCH;
        }
        if (*pattern == '?') {
            if (*text == '\0')
                return FNM_NOMATCH;
            pattern++;
            text++;
            continue;
        }
        if (*pattern == '[') {
            int negate = 0;
            int matched = 0;
            pattern++;
            if (*pattern == '!' || *pattern == '^') {
                negate = 1;
                pattern++;
            }
            while (*pattern != '\0' && *pattern != ']') {
                if (pattern[1] == '-' && pattern[2] != '\0' && pattern[2] != ']') {
                    if ((unsigned char)*text >= (unsigned char)pattern[0] &&
                        (unsigned char)*text <= (unsigned char)pattern[2])
                        matched = 1;
                    pattern += 3;
                } else {
                    if (*text == *pattern)
                        matched = 1;
                    pattern++;
                }
            }
            if (*pattern == ']')
                pattern++;
            if (*text == '\0' || matched == negate)
                return FNM_NOMATCH;
            text++;
            continue;
        }
        if (*pattern == '\\' && !(flags & FNM_NOESCAPE) && pattern[1] != '\0')
            pattern++;
        if (*pattern != *text)
            return FNM_NOMATCH;
        pattern++;
        if (*text != '\0')
            text++;
    }
    return *text == '\0' ? 0 : FNM_NOMATCH;
}

int fnmatch(const char *pattern, const char *text, int flags)
{
    return v7_fnmatch_internal(pattern, text, flags);
}

intmax_t strtoimax(const char *text, char **end, int base)
{
    return (intmax_t)strtol(text, end, base);
}

uintmax_t strtoumax(const char *text, char **end, int base)
{
    return (uintmax_t)strtoul(text, end, base);
}

intmax_t imaxabs(intmax_t value)
{
    return value < 0 ? -value : value;
}

int utime(const char *path, const struct utimbuf *times)
{
    int32_t tv[2];
    int r;

    if (path == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (times != NULL) {
        tv[0] = (int32_t)times->actime;
        tv[1] = (int32_t)times->modtime;
    } else {
        int32_t now = v7_time(NULL);
        tv[0] = now;
        tv[1] = now;
    }
    r = v7_utime(path, tv);
    if (r < 0) {
        errno = v7_errno;
        return -1;
    }
    return 0;
}

unsigned int alarm(unsigned int seconds)
{
    int r = v7_alarm((int)seconds);
    if (r < 0) {
        errno = v7_errno;
        return 0;
    }
    return (unsigned int)r;
}

int pause(void)
{
    int r = v7_pause();
    if (r < 0)
        errno = v7_errno;
    return r;
}

int pthread_rwlock_tryrdlock(pthread_rwlock_t *rwlock)
{
    if (rwlock == NULL)
        return EINVAL;
    if (rwlock->writer != 0)
        return EBUSY;
    rwlock->readers++;
    return 0;
}

int pthread_rwlock_trywrlock(pthread_rwlock_t *rwlock)
{
    if (rwlock == NULL)
        return EINVAL;
    if (rwlock->writer != 0 || rwlock->readers > 0)
        return EBUSY;
    rwlock->writer = 1;
    return 0;
}

int pthread_key_delete(pthread_key_t key)
{
    return v7_tls_delete_key(key) == 0 ? 0 : EINVAL;
}

int getpwnam_r(const char *name, struct passwd *entry, char *buffer, size_t buffer_size, struct passwd **result)
{
    struct passwd *found = getpwnam(name);
    if (found == NULL || buffer_size < 16) {
        *result = NULL;
        return found == NULL ? ENOENT : ERANGE;
    }
    (void)buffer;
    *entry = *found;
    *result = entry;
    return 0;
}

FILE *freopen(const char *path, const char *mode, FILE *stream)
{
    (void)path;
    (void)mode;
    return stream;
}

int fscanf(FILE *stream, const char *format, ...)
{
    (void)stream;
    (void)format;
    return EOF;
}

#include <sys/uio.h>
#include <sys/stat.h>

uid_t geteuid(void)
{
    return getuid();
}

gid_t getegid(void)
{
    return getgid();
}

int sprintf(char *buffer, const char *format, ...)
{
    va_list arguments;
    int written;

    va_start(arguments, format);
    written = vsnprintf(buffer, 0x7FFFFFFFU, format, arguments);
    va_end(arguments);
    return written;
}

int vsprintf(char *buffer, const char *format, va_list arguments)
{
    return vsnprintf(buffer, 0x7FFFFFFFU, format, arguments);
}

int setvbuf(FILE *stream, char *buffer, int mode, size_t size)
{
    (void)stream;
    (void)buffer;
    (void)mode;
    (void)size;
    return 0;
}

ssize_t readv(int fd, const struct iovec *iov, int iov_count)
{
    ssize_t total = 0;
    for (int index = 0; index < iov_count; index++) {
        ssize_t done = read(fd, iov[index].iov_base, iov[index].iov_len);
        if (done < 0)
            return total > 0 ? total : -1;
        total += done;
        if ((size_t)done < iov[index].iov_len)
            break;
    }
    return total;
}

ssize_t writev(int fd, const struct iovec *iov, int iov_count)
{
    ssize_t total = 0;
    for (int index = 0; index < iov_count; index++) {
        ssize_t done = write(fd, iov[index].iov_base, iov[index].iov_len);
        if (done < 0)
            return total > 0 ? total : -1;
        total += done;
    }
    return total;
}

static void reunix_fill_statvfs(struct statvfs *result)
{
    memset(result, 0, sizeof(*result));
    result->f_bsize = 512;
    result->f_frsize = 512;
    result->f_blocks = 65536;
    result->f_bfree = 32768;
    result->f_bavail = 32768;
    result->f_files = 4096;
    result->f_ffree = 2048;
    result->f_favail = 2048;
    result->f_fsid = 1;
    result->f_namemax = 14;
}

int statvfs(const char *path, struct statvfs *result)
{
    struct stat st;
    if (path == NULL || result == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (stat(path, &st) < 0)
        return -1;
    reunix_fill_statvfs(result);
    return 0;
}

int fstatvfs(int fd, struct statvfs *result)
{
    struct stat st;
    if (result == NULL) {
        errno = EFAULT;
        return -1;
    }
    if (fstat(fd, &st) < 0)
        return -1;
    reunix_fill_statvfs(result);
    return 0;
}

ssize_t sendmsg(int sockfd, const struct msghdr *msg, int flags)
{
    size_t total = 0;
    size_t offset = 0;
    char *flat;
    size_t i;
    ssize_t r;

    if (msg == NULL) {
        errno = EFAULT;
        return -1;
    }
    for (i = 0; i < (size_t)msg->msg_iovlen; i++)
        total += msg->msg_iov[i].iov_len;
    if (total == 0)
        return send(sockfd, "", 0, flags);
    flat = (char *)malloc(total);
    if (flat == NULL) {
        errno = ENOMEM;
        return -1;
    }
    for (i = 0; i < (size_t)msg->msg_iovlen; i++) {
        memcpy(flat + offset, msg->msg_iov[i].iov_base, msg->msg_iov[i].iov_len);
        offset += msg->msg_iov[i].iov_len;
    }
    r = send(sockfd, flat, total, flags);
    free(flat);
    return r;
}

ssize_t recvmsg(int sockfd, struct msghdr *msg, int flags)
{
    size_t total = 0;
    size_t copied = 0;
    char *flat;
    size_t i;
    ssize_t r;

    if (msg == NULL) {
        errno = EFAULT;
        return -1;
    }
    for (i = 0; i < (size_t)msg->msg_iovlen; i++)
        total += msg->msg_iov[i].iov_len;
    if (total == 0) {
        msg->msg_flags = 0;
        return 0;
    }
    flat = (char *)malloc(total);
    if (flat == NULL) {
        errno = ENOMEM;
        return -1;
    }
    r = recv(sockfd, flat, total, flags);
    if (r > 0) {
        for (i = 0; i < (size_t)msg->msg_iovlen && copied < (size_t)r; i++) {
            size_t take = msg->msg_iov[i].iov_len;
            if (take > (size_t)r - copied)
                take = (size_t)r - copied;
            memcpy(msg->msg_iov[i].iov_base, flat + copied, take);
            copied += take;
        }
        msg->msg_flags = 0;
    }
    free(flat);
    return r;
}

const struct in6_addr in6addr_any = IN6ADDR_ANY_INIT;
const struct in6_addr in6addr_loopback = IN6ADDR_LOOPBACK_INIT;

int inet_pton(int family, const char *text, void *address)
{
    if (family == AF_INET && address != NULL) {
        struct in_addr parsed;
        if (!inet_aton(text, &parsed))
            return 0;
        memcpy(address, &parsed, sizeof(parsed));
        return 1;
    }
    if (family == 10 && address != NULL) {
        uint8_t *bytes = (uint8_t *)address;
        const char *cursor = text;
        memset(bytes, 0, 16);
        for (int group = 0; group < 8; group++) {
            unsigned value = 0;
            int digits = 0;
            while (*cursor >= '0' && *cursor <= '9' && digits < 4) {
                value = value * 16U + (unsigned)(*cursor - '0');
                cursor++;
                digits++;
            }
            while ((*cursor >= 'a' && *cursor <= 'f') || (*cursor >= 'A' && *cursor <= 'F')) {
                value = value * 16U + (unsigned)(*cursor >= 'a' ? *cursor - 'a' + 10 : *cursor - 'A' + 10);
                cursor++;
                digits++;
            }
            if (digits == 0 || value > 0xFFFFU)
                return 0;
            bytes[group * 2] = (uint8_t)(value >> 8);
            bytes[group * 2 + 1] = (uint8_t)(value & 0xFF);
            if (group < 7) {
                if (*cursor != ':')
                    return 0;
                cursor++;
            }
        }
        return *cursor == '\0' ? 1 : 0;
    }
    return 0;
}

const char *inet_ntop(int family, const void *address, char *text, size_t size)
{
    if (text == NULL || size == 0)
        return NULL;
    if (family == AF_INET && address != NULL) {
        const uint8_t *bytes = (const uint8_t *)address;
        snprintf(text, size, "%u.%u.%u.%u", bytes[0], bytes[1], bytes[2], bytes[3]);
        return text;
    }
    if (family == 10 && address != NULL) {
        const uint8_t *bytes = (const uint8_t *)address;
        char buffer[64];
        size_t used = 0;
        buffer[0] = '\0';
        for (int group = 0; group < 8; group++) {
            unsigned value = ((unsigned)bytes[group * 2] << 8) | bytes[group * 2 + 1];
            int written = snprintf(buffer + used, sizeof(buffer) - used, group == 0 ? "%x" : ":%x", value);
            if (written > 0)
                used += (size_t)written;
        }
        strncpy(text, buffer, size - 1);
        text[size - 1] = '\0';
        return text;
    }
    text[0] = '\0';
    return NULL;
}

char *inet_ntoa(struct in_addr address)
{
    static char text[16];

    return (char *)inet_ntop(AF_INET, &address, text, sizeof(text));
}

#include <netdb.h>

struct servent *getservbyname(const char *name, const char *proto)
{
    (void)name;
    (void)proto;
    return NULL;
}

struct servent *getservbyport(int port, const char *proto)
{
    (void)port;
    (void)proto;
    return NULL;
}

static int dns_parse_ip(const char *text, unsigned char out[4])
{
    int i;

    if (text == NULL)
        return -1;
    for (i = 0; i < 4; i++) {
        int value = 0;
        int digits = 0;

        while (*text >= '0' && *text <= '9') {
            value = value * 10 + (*text - '0');
            if (value > 255)
                return -1;
            digits = 1;
            text++;
        }
        if (!digits)
            return -1;
        out[i] = (unsigned char)value;
        if (i < 3) {
            if (*text != '.')
                return -1;
            text++;
        }
    }
    return (*text == '\0' || *text == ' ' || *text == '\t' ||
        *text == '\n' || *text == '\r') ? 0 : -1;
}

static struct hostent dns_hostent;
static char dns_host_name[256];
static unsigned char dns_host_addr[4];
static char *dns_host_addr_list[2];
static char *dns_host_aliases[1];

struct hostent *gethostbyname(const char *name)
{
    unsigned char addr[4];

    if (name == NULL || *name == '\0') {
        h_errno = HOST_NOT_FOUND;
        return NULL;
    }
    if (strcmp(name, "localhost") == 0) {
        addr[0] = 127;
        addr[1] = 0;
        addr[2] = 0;
        addr[3] = 1;
    } else if (dns_parse_ip(name, addr) != 0) {
        unsigned int be = 0;
        int r = reunix_dns_resolve(name, &be);

        if (r != 0) {
            h_errno = r == -2 ? TRY_AGAIN : HOST_NOT_FOUND;
            return NULL;
        }
        memcpy(addr, &be, 4);
    }
    strncpy(dns_host_name, name, sizeof(dns_host_name) - 1);
    dns_host_name[sizeof(dns_host_name) - 1] = '\0';
    memcpy(dns_host_addr, addr, 4);
    dns_host_addr_list[0] = (char *)dns_host_addr;
    dns_host_addr_list[1] = NULL;
    dns_host_aliases[0] = NULL;
    dns_hostent.h_name = dns_host_name;
    dns_hostent.h_aliases = dns_host_aliases;
    dns_hostent.h_addrtype = AF_INET;
    dns_hostent.h_length = 4;
    dns_hostent.h_addr_list = dns_host_addr_list;
    h_errno = 0;
    return &dns_hostent;
}

extern int reunix_sockaddr_from_state(int sockfd, struct sockaddr *addr,
    socklen_t *addrlen);
extern int reunix_sock_anon_connected(int sockfd, int peer);

static int reunix_getname_impl(int sockfd, struct sockaddr *addr,
    socklen_t *addrlen, int peer)
{
    struct v7_sock_req req;
    struct sockaddr_in in;
    socklen_t need;
    int r;

    if (addr == NULL || addrlen == NULL) {
        errno = EFAULT;
        return -1;
    }
    memset(&req, 0, sizeof(req));
    req.op = peer ? V7_SOCKOP_GETPEERNAME : V7_SOCKOP_GETSOCKNAME;
    req.a0 = sockfd;
    r = v7_socketcall(&req);
    if (r < 0) {
        int err = v7_errno;

        if (err == ENOTCONN) {
            /* The kernel does not name unnamed AF_UNIX sockets. */
            if (reunix_sock_anon_connected(sockfd, peer) &&
                reunix_sockaddr_from_state(sockfd, addr, addrlen) == 0)
                return 0;
            errno = ENOTCONN;
            return -1;
        }
        errno = (err == EINVAL || err == EBADF || err == 0) ?
            ENOTSOCK : err;
        return -1;
    }
    req.path[sizeof(req.path) - 1] = '\0';
    if (strncmp(req.path, "net:", 4) == 0 ||
        strncmp(req.path, "inet:", 5) == 0) {
        memset(&in, 0, sizeof(in));
        in.sin_family = AF_INET;
        if (strncmp(req.path, "net:", 4) == 0) {
            unsigned int parts[5] = { 0, 0, 0, 0, 0 };
            const char *p = req.path + 4;
            int idx = 0;
            int digits = 0;

            while (*p && idx < 5) {
                if (*p >= '0' && *p <= '9') {
                    parts[idx] = parts[idx] * 10U +
                        (unsigned int)(*p - '0');
                    digits = 1;
                } else if (*p == '.' || *p == ':') {
                    if (!digits)
                        break;
                    idx++;
                    digits = 0;
                } else {
                    break;
                }
                p++;
            }
            if (idx != 4 || !digits) {
                errno = EINVAL;
                return -1;
            }
            in.sin_addr.s_addr = htonl((parts[0] << 24) |
                (parts[1] << 16) | (parts[2] << 8) | parts[3]);
            in.sin_port = htons((uint16_t)parts[4]);
        } else {
            in.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            in.sin_port = htons((uint16_t)atoi(req.path + 5));
        }
        if (*addrlen < sizeof(in)) {
            need = *addrlen;
            if (need > 0)
                memcpy(addr, &in, need);
            *addrlen = sizeof(in);
            return 0;
        }
        memcpy(addr, &in, sizeof(in));
        *addrlen = sizeof(in);
        return 0;
    }
    errno = EAFNOSUPPORT;
    return -1;
}

int getsockname(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
    return reunix_getname_impl(sockfd, addr, addrlen, 0);
}

int getpeername(int sockfd, struct sockaddr *addr, socklen_t *addrlen)
{
    return reunix_getname_impl(sockfd, addr, addrlen, 1);
}

int accept4(int sockfd, struct sockaddr *addr, socklen_t *addrlen, int flags)
{
    (void)flags;
    return accept(sockfd, addr, addrlen);
}

FILE *setmntent(const char *filename, const char *type)
{
    return fopen(filename, type);
}

struct mntent *getmntent(FILE *stream)
{
    (void)stream;
    return NULL;
}

int endmntent(FILE *stream)
{
    if (stream != NULL)
        fclose(stream);
    return 1;
}

char *hasmntopt(const struct mntent *entry, const char *option)
{
    (void)entry;
    (void)option;
    return NULL;
}

int dn_comp(const char *src, unsigned char *dst, int dstsiz, unsigned char **dnptrs, unsigned char **lastdnptr)
{
    (void)src; (void)dst; (void)dstsiz; (void)dnptrs; (void)lastdnptr;
    return -1;
}

int dn_expand(const unsigned char *msg, const unsigned char *eomorig, const unsigned char *comp_dn, char *exp_dn, int length)
{
    const unsigned char *p = comp_dn;
    const unsigned char *eom = eomorig != NULL ? eomorig : msg + REUNIX_DNS_MAX_MSG;
    int out = 0;
    int jumped = 0;
    int guard = 0;
    int consumed = -1;

    if (msg == NULL || comp_dn == NULL || exp_dn == NULL || length <= 0)
        return -1;
    while (p >= msg && p < eom) {
        unsigned char c = *p;

        if (c == 0) {
            if (!jumped)
                consumed = (int)(p - comp_dn) + 1;
            break;
        }
        if ((c & 0xc0) == 0xc0) {
            int offset;

            if (p + 1 >= eom)
                return -1;
            offset = ((c & 0x3f) << 8) | p[1];
            if (!jumped)
                consumed = (int)(p - comp_dn) + 2;
            p = msg + offset;
            jumped = 1;
            if (++guard > 32)
                return -1;
            continue;
        }
        if ((c & 0xc0) != 0 || c > 63)
            return -1;
        p++;
        if (p + c > eom)
            return -1;
        if (out != 0) {
            if (out + 1 >= length)
                return -1;
            exp_dn[out++] = '.';
        }
        if (out + c >= length)
            return -1;
        memcpy(exp_dn + out, p, c);
        out += c;
        p += c;
    }
    if (consumed < 0 || out >= length)
        return -1;
    exp_dn[out] = '\0';
    return consumed;
}

int ns_name_uncompress(const unsigned char *msg, const unsigned char *eom, const unsigned char *src, char *dst, size_t dstsiz)
{
    if (dstsiz > (size_t)0x7fffffff)
        dstsiz = (size_t)0x7fffffff;
    return dn_expand(msg, eom, src, dst, (int)dstsiz);
}

int ns_name_compress(const char *src, unsigned char *dst, size_t dstsiz, const unsigned char **dnptrs, const unsigned char **lastdnptr)
{
    (void)src; (void)dst; (void)dstsiz; (void)dnptrs; (void)lastdnptr;
    return -1;
}

int ns_name_skip(const unsigned char **ptrptr, const unsigned char *eom)
{
    (void)ptrptr; (void)eom;
    return -1;
}

const char *ns_strerror(int result)
{
    (void)result;
    return "Resolver error";
}

int inet_aton(const char *text, struct in_addr *address)
{
    unsigned int parts[4] = { 0, 0, 0, 0 };
    int index = 0;
    const char *cursor = text;

    if (text == NULL || address == NULL)
        return 0;
    while (*cursor != '\0') {
        if (*cursor < '0' || *cursor > '9')
            return 0;
        parts[index] = parts[index] * 10U + (unsigned int)(*cursor - '0');
        if (parts[index] > 255U)
            return 0;
        cursor++;
        if (*cursor == '.') {
            index++;
            if (index > 3)
                return 0;
            cursor++;
        } else if (*cursor != '\0') {
            return 0;
        }
    }
    address->s_addr = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3];
    return 1;
}

int fstatat(int fd, const char *path, struct stat *st, int flags)
{
    (void)fd;
    if (flags & 0x100)
        return lstat(path, st);
    return stat(path, st);
}

int futimens(int fd, const void *times)
{
    (void)fd;
    (void)times;
    return 0;
}

int utimensat(int fd, const char *path, const void *times, int flags)
{
    (void)fd;
    (void)path;
    (void)times;
    (void)flags;
    return 0;
}

#include <grp.h>

static struct group v7_group_entry;
static char v7_group_name[16] = "root";

struct group *getgrgid(gid_t gid)
{
    (void)gid;
    v7_group_entry.gr_name = v7_group_name;
    v7_group_entry.gr_passwd = (char *)"";
    v7_group_entry.gr_gid = 0;
    v7_group_entry.gr_mem = NULL;
    return &v7_group_entry;
}

struct group *getgrnam(const char *name)
{
    (void)name;
    return getgrgid(0);
}

int getgrgid_r(gid_t gid, struct group *entry, char *buffer, size_t buffer_size, struct group **result)
{
    struct group *found = getgrgid(gid);
    if (found == NULL || buffer_size < 16) {
        *result = NULL;
        return found == NULL ? ENOENT : ERANGE;
    }
    (void)buffer;
    *entry = *found;
    *result = entry;
    return 0;
}

#include <syslog.h>
#include <regex.h>

int regcomp(regex_t *preg, const char *regex, int cflags)
{
    (void)regex;
    if (preg == NULL)
        return REG_BADPAT;
    preg->flags = cflags;
    preg->private = NULL;
    return 0;
}

int regexec(const regex_t *preg, const char *string, size_t nmatch,
            regmatch_t pmatch[], int eflags)
{
    (void)preg;
    (void)string;
    (void)nmatch;
    (void)pmatch;
    (void)eflags;
    return REG_NOMATCH;
}

size_t regerror(int errcode, const regex_t *preg, char *errbuf, size_t errbuf_size)
{
    (void)errcode;
    (void)preg;
    if (errbuf != NULL && errbuf_size > 0)
        errbuf[0] = '\0';
    return 0;
}

void regfree(regex_t *preg)
{
    (void)preg;
}

static const char *reunix_syslog_ident = "reunix";

void openlog(const char *ident, int option, int facility)
{
    (void)option;
    (void)facility;
    if (ident != NULL)
        reunix_syslog_ident = ident;
}

void vsyslog(int priority, const char *format, va_list args)
{
    (void)priority;
    fprintf(stderr, "%s: ", reunix_syslog_ident);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
}

void syslog(int priority, const char *format, ...)
{
    va_list args;

    va_start(args, format);
    vsyslog(priority, format, args);
    va_end(args);
}

void closelog(void)
{
}

int initgroups(const char *user, gid_t group)
{
    (void)user;
    (void)group;
    return setgroups(0, NULL);
}

int getgrnam_r(const char *name, struct group *entry, char *buffer, size_t buffer_size, struct group **result)
{
    struct group *found = getgrnam(name);
    if (found == NULL || buffer_size < 16) {
        *result = NULL;
        return found == NULL ? ENOENT : ERANGE;
    }
    (void)buffer;
    *entry = *found;
    *result = entry;
    return 0;
}

int openat(int fd, const char *pathname, int flags, ...)
{
    (void)fd;
    return open(pathname, flags, 0);
}

int getnameinfo(const struct sockaddr *addr, socklen_t addrlen, char *host, socklen_t hostlen,
                char *service, socklen_t servicelen, int flags)
{
    const struct sockaddr_in *sin;
    unsigned int a;
    unsigned int p;

    if (addr == NULL || addrlen < (socklen_t)sizeof(struct sockaddr_in) ||
        addr->sa_family != AF_INET)
        return EAI_FAMILY;
    sin = (const struct sockaddr_in *)addr;
    a = ntohl(sin->sin_addr.s_addr);
    p = ntohs(sin->sin_port);
    if (host != NULL && hostlen > 0) {
        if ((flags & NI_NAMEREQD) != 0 && (flags & NI_NUMERICHOST) == 0)
            return EAI_NONAME;
        snprintf(host, hostlen, "%u.%u.%u.%u", (a >> 24) & 0xffU,
            (a >> 16) & 0xffU, (a >> 8) & 0xffU, a & 0xffU);
    }
    if (service != NULL && servicelen > 0) {
        if (p == 0)
            service[0] = '\0';
        else
            snprintf(service, servicelen, "%u", p);
    }
    return 0;
}

int chown(const char *path, uid_t owner, gid_t group)
{
    return v7_chown(path, (int)owner, (int)group);
}

int lchown(const char *path, uid_t owner, gid_t group)
{
    return chown(path, owner, group);
}

int fchown(int fd, uid_t owner, gid_t group)
{
    (void)fd;
    (void)owner;
    (void)group;
    return 0;
}

/* NOSONAR: C library rand() is required by Fontconfig/GLib; not security-sensitive. */
static unsigned int reunix_rand_state = 1U;

int rand(void)
{
    reunix_rand_state = reunix_rand_state * 1103515245U + 12345U;
    return (int)((reunix_rand_state >> 1) & 0x7fffffffU);
}

void srand(unsigned int seed)
{
    reunix_rand_state = seed;
}

long random(void)
{
    return (long)rand();
}

void srandom(unsigned int seed)
{
    srand(seed);
}

long lrand48(void)
{
    return (long)rand(); /* NOSONAR: C library rand() API */
}

void srand48(long seed)
{
    srand((unsigned int)seed); /* NOSONAR: C library srand() API */
}

int utimes(const char *path, const struct timeval times[2])
{
    return utimensat(-100, path, times, 0);
}

static int v7_path_pop(const char *out, const char *dst)
{
    while (dst > out) {
        dst--;
        if (*dst == '/')
            break;
    }
    return (int)(dst - out);
}

static void v7_path_normalize(const char *combined, char *out, size_t cap)
{
    const char *src = combined;
    char *dst = out;
    const char *end = out + cap - 1U;

    while (*src != '\0' && dst < end) {
        if (*src == '/') {
            src++;
            continue;
        }
        if (src[0] == '.' && (src[1] == '/' || src[1] == '\0')) {
            src++;
            continue;
        }
        if (src[0] == '.' && src[1] == '.' && (src[2] == '/' || src[2] == '\0')) {
            dst = out + v7_path_pop(out, dst);
            src += 2;
            continue;
        }
        if (dst > out && dst[-1] != '/')
            *dst++ = '/';
        while (*src != '\0' && *src != '/' && dst < end)
            *dst++ = *src++;
    }
    if (dst == out)
        *dst++ = '/';
    *dst = '\0';
}

char *realpath(const char *path, char *resolved)
{
    static char fallback[1024];
    char combined[1024];
    char *out;
    size_t len;
    struct stat st;

    if (path == NULL)
        return NULL;
    if (path[0] == '/') {
        strncpy(combined, path, sizeof(combined) - 1U);
        combined[sizeof(combined) - 1U] = '\0';
    } else {
        if (getcwd(combined, sizeof(combined)) == NULL)
            return NULL;
        len = strlen(combined);
        if (len + 1U + strlen(path) >= sizeof(combined))
            return NULL;
        if (len == 0 || combined[len - 1U] != '/')
            combined[len++] = '/';
        strcpy(combined + len, path);
    }
    out = resolved != NULL ? resolved : fallback;
    v7_path_normalize(combined, out, 1024U);
    if (stat(out, &st) < 0)
        return NULL;
    return out;
}

static int v7_isspace(int c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

static const char *v7_skip_ws(const char *s)
{
    while (v7_isspace((unsigned char)*s))
        s++;
    return s;
}

struct v7_scan_spec {
    int width;
    int suppress;
    int lmod;
    char conv;
};

static int v7_parse_scan_spec(const char **pf, struct v7_scan_spec *sp)
{
    const char *f = *pf;

    sp->width = 0;
    sp->suppress = 0;
    sp->lmod = 0;
    while (*f >= '0' && *f <= '9') {
        sp->width = sp->width * 10 + (*f - '0');
        f++;
    }
    if (*f == '*') {
        sp->suppress = 1;
        f++;
    }
    while (*f == 'h' || *f == 'l' || *f == 'L' || *f == 'j' || *f == 'z' || *f == 't') {
        if (*f == 'l' || *f == 'j' || *f == 'z' || *f == 't' || *f == 'L')
            sp->lmod++;
        f++;
    }
    sp->conv = *f;
    if (*f != '\0')
        f++;
    *pf = f;
    return 1;
}

static int v7_scan_integer(const char **ps, const struct v7_scan_spec *sp, va_list *ap)
{
    char *end = NULL;
    int base = 10;

    if (sp->conv == 'x' || sp->conv == 'X')
        base = 16;
    else if (sp->conv == 'o')
        base = 8;
    else if (sp->conv == 'i')
        base = 0;
    if (sp->conv == 'u' || sp->conv == 'x' || sp->conv == 'X' || sp->conv == 'o') {
        unsigned long uv = strtoul(*ps, &end, base);
        if (end == *ps)
            return 0;
        if (!sp->suppress) {
            if (sp->lmod > 0)
                *va_arg(*ap, unsigned long *) = uv;
            else
                *va_arg(*ap, unsigned int *) = (unsigned int)uv;
        }
    } else {
        long sv = strtol(*ps, &end, base);
        if (end == *ps)
            return 0;
        if (!sp->suppress) {
            if (sp->lmod > 0)
                *va_arg(*ap, long *) = sv;
            else
                *va_arg(*ap, int *) = (int)sv;
        }
    }
    *ps = end;
    return 1;
}

static int v7_scan_float(const char **ps, const struct v7_scan_spec *sp, va_list *ap)
{
    char *end = NULL;
    double d = strtod(*ps, &end);

    if (end == *ps)
        return 0;
    if (!sp->suppress) {
        if (sp->lmod > 0)
            *va_arg(*ap, double *) = d;
        else
            *va_arg(*ap, float *) = (float)d;
    }
    *ps = end;
    return 1;
}

static int v7_scan_string(const char **ps, const struct v7_scan_spec *sp, va_list *ap)
{
    const char *s = *ps;
    char *out = sp->suppress ? NULL : va_arg(*ap, char *);
    int n = 0;

    while (*s != '\0' && !v7_isspace((unsigned char)*s) && (sp->width == 0 || n < sp->width)) {
        if (out != NULL)
            out[n] = *s;
        n++;
        s++;
    }
    if (n == 0)
        return 0;
    if (out != NULL)
        out[n] = '\0';
    *ps = s;
    return 1;
}

static int v7_scan_chars(const char **ps, const struct v7_scan_spec *sp, va_list *ap)
{
    const char *s = *ps;
    char *out = sp->suppress ? NULL : va_arg(*ap, char *);
    int width = sp->width > 0 ? sp->width : 1;
    int n = 0;

    while (n < width && *s != '\0') {
        if (out != NULL)
            out[n] = *s;
        n++;
        s++;
    }
    if (n == 0)
        return 0;
    *ps = s;
    return 1;
}

static int v7_scan_set(const char **ps, const char **pf, const struct v7_scan_spec *sp, va_list *ap)
{
    const char *f = *pf;
    const char *s = *ps;
    char setbuf[256];
    int setlen = 0;
    int negate = 0;
    int n = 0;
    char *out = sp->suppress ? NULL : va_arg(*ap, char *);

    if (*f == '^') {
        negate = 1;
        f++;
    }
    if (*f == ']')
        setbuf[setlen++] = *f++;
    while (*f != '\0' && *f != ']' && setlen < 255)
        setbuf[setlen++] = *f++;
    if (*f == ']')
        f++;
    *pf = f;
    while (*s != '\0' && (sp->width == 0 || n < sp->width)) {
        int in_set = 0;
        int i;
        for (i = 0; i < setlen; i++) {
            if (*s == setbuf[i]) {
                in_set = 1;
                break;
            }
        }
        if (negate)
            in_set = !in_set;
        if (!in_set)
            break;
        if (out != NULL)
            out[n] = *s;
        n++;
        s++;
    }
    if (n == 0)
        return 0;
    if (out != NULL)
        out[n] = '\0';
    *ps = s;
    return 1;
}

static int v7_scan_one(const char **ps, const char **pf, struct v7_scan_spec *sp, va_list *ap)
{
    if (sp->conv == 'n') {
        if (!sp->suppress) {
            int *out = va_arg(*ap, int *);
            if (out != NULL)
                *out = (int)(*ps - *pf);
        }
        return 1;
    }
    if (sp->conv != 'c' && sp->conv != '[')
        *ps = v7_skip_ws(*ps);
    switch (sp->conv) {
    case 'd':
    case 'i':
    case 'u':
    case 'x':
    case 'X':
    case 'o':
        return v7_scan_integer(ps, sp, ap);
    case 'f':
    case 'e':
    case 'g':
    case 'E':
    case 'G':
        return v7_scan_float(ps, sp, ap);
    case 's':
        return v7_scan_string(ps, sp, ap);
    case 'c':
        return v7_scan_chars(ps, sp, ap);
    case '[':
        return v7_scan_set(ps, pf, sp, ap);
    default:
        return 0;
    }
}

static int v7_scan_literal(const char **ps, const char **pf)
{
    const char *s = *ps;
    const char *f = *pf;

    if (v7_isspace((unsigned char)*f)) {
        *ps = v7_skip_ws(s);
        (*pf)++;
        return 1;
    }
    if (*f == '%')
        f++;
    if (*s != *f)
        return 0;
    *ps = s + 1;
    *pf = f + 1;
    return 1;
}

static void v7_scan_count(const struct v7_scan_spec *sp, va_list *ap,
                          const char *s, const char *str)
{
    int *out;

    if (sp->suppress)
        return;
    out = va_arg(*ap, int *);
    if (out != NULL)
        *out = (int)(s - str);
}

int vsscanf(const char *str, const char *format, va_list ap)
{
    const char *s = str;
    const char *f = format;
    int matched = 0;
    int stop = 0;

    if (str == NULL || format == NULL)
        return 0;
    while (*f != '\0' && !stop) {
        struct v7_scan_spec sp;
        if (*f != '%' || f[1] == '%') {
            if (!v7_scan_literal(&s, &f))
                stop = 1;
            continue;
        }
        f++;
        v7_parse_scan_spec(&f, &sp);
        if (sp.conv == 'n') {
            v7_scan_count(&sp, &ap, s, str);
            continue;
        }
        if (!v7_scan_one(&s, &f, &sp, (va_list *)&ap))
            stop = 1;
        else
            matched++;
    }
    return matched;
}

int sscanf(const char *str, const char *format, ...) /* NOSONAR: POSIX variadic API */
{
    va_list ap;
    int result;

    va_start(ap, format);
    result = vsscanf(str, format, ap);
    va_end(ap);
    return result;
}

void errx(int eval, const char *format, ...)
{
    va_list ap;
    va_start(ap, format);
    vfprintf(stderr, format, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(eval);
}

void warnx(const char *format, ...)
{
    va_list ap;
    va_start(ap, format);
    vfprintf(stderr, format, ap);
    va_end(ap);
    fputc('\n', stderr);
}

void err(int eval, const char *format, ...)
{
    va_list ap;
    va_start(ap, format);
    vfprintf(stderr, format, ap);
    va_end(ap);
    fprintf(stderr, ": error\n");
    exit(eval);
}

void warn(const char *format, ...)
{
    va_list ap;
    va_start(ap, format);
    vfprintf(stderr, format, ap);
    va_end(ap);
    fprintf(stderr, ": warning\n");
}
