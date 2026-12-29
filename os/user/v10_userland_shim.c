/* ReUnix project code; not part of original Research Unix V7. */

#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <v7_sys.h>

void perror(const char *prefix)
{
    if (prefix != NULL && prefix[0] != '\0') {
        v7_write(2, prefix, strlen(prefix));
        v7_write(2, ": ", 2);
    }
    v7_write(2, "error\n", 6);
}

int getc(FILE *stream)
{
    return fgetc(stream);
}

#undef putc
int putc(int ch, FILE *stream)
{
    return fputc(ch, stream);
}

int sprintf(char *buffer, const char *format, ...) /* NOSONAR: stdio API */
{
    va_list args;
    int result;
    va_start(args, format);
    result = vsnprintf(buffer, 65535U, format, args);
    va_end(args);
    return result;
}

void rewind(FILE *stream)
{
    if (stream != NULL) {
        (void)fseek(stream, 0L, SEEK_SET);
        stream->eof = 0;
        stream->error = 0;
    }
}

void cfree(void *pointer)
{
    free(pointer);
}

int fileno(FILE *stream)
{
    return stream != NULL ? stream->fd : -1;
}

char *ttyname(int descriptor)
{
    static char name[32];
    (void)descriptor;
    strcpy(name, "/dev/console");
    return name;
}

void sync(void)
{
    v7_sync();
}

unsigned int sleep(unsigned int seconds)
{
    long target = (long)v7_time(NULL) + (long)seconds;
    while ((long)v7_time(NULL) < target) {
        /* V7 has no alarm/pause wrapper here; spin until the deadline. */
    }
    return 0;
}

static unsigned long random_seed = 1UL;

void srand(unsigned int seed)
{
    random_seed = seed;
}

int nrand(int n)
{
    random_seed = random_seed * 1103515245UL + 12345UL;
    if (n <= 1) {
        return 0;
    }
    return (int)((random_seed >> 16) % (unsigned long)n);
}

double frand(void)
{
    random_seed = random_seed * 1103515245UL + 12345UL;
    return (double)((random_seed >> 16) & 0x7fffU) / 32768.0;
}

double atof(const char *text)
{
    double value = 0.0;
    double scale = 0.1;
    int sign = 1;
    int seen_dot = 0;

    if (text == NULL) {
        return 0.0;
    }
    while (*text == ' ' || *text == '\t' || *text == '\n') {
        text++;
    }
    if (*text == '-') {
        sign = -1;
        text++;
    } else if (*text == '+') {
        text++;
    }
    while (*text != '\0') {
        if (*text == '.' && !seen_dot) {
            seen_dot = 1;
        } else if (*text >= '0' && *text <= '9') {
            if (seen_dot) {
                value += (double)(*text - '0') * scale;
                scale *= 0.1;
            } else {
                value = value * 10.0 + (double)(*text - '0');
            }
        } else {
            break;
        }
        text++;
    }
    return sign * value;
}

extern char *getcwd(char *buffer, size_t size);

char *getwd(char *buffer)
{
    return getcwd(buffer, 1024);
}

char *sys_errlist[] = {
    "Success", "Invalid argument", "No such file or directory",
    "No such process", "Permission denied", "File exists",
    "Bad file descriptor", "Not a directory", "Is a directory"
};
int sys_nerr = 9;

int nice(int increment)
{
    return v7_setprio(v7_getpid(), increment);
}

int execvp(const char *file, char *const argv[])
{
    const char *path;
    char candidate[256];

    if (file == NULL) {
        return -1;
    }
    if (strchr(file, '/') != NULL) {
        return v7_execve(file, argv, NULL);
    }
    path = getenv("PATH");
    if (path == NULL) {
        path = "/usr/bin:/bin";
    }
    while (*path != '\0') {
        const char *end = strchr(path, ':');
        size_t length = end != NULL ? (size_t)(end - path) : strlen(path);
        if (length > 0 && length + strlen(file) + 2 < sizeof(candidate)) {
            memcpy(candidate, path, length);
            candidate[length] = '/';
            strcpy(candidate + length + 1, file);
            (void)v7_execve(candidate, argv, NULL);
        }
        if (end == NULL) {
            break;
        }
        path = end + 1;
    }
    return -1;
}

int mknod(const char *path, int mode, int dev)
{
    return v7_mknod(path, mode, dev);
}

int sgn(int value)
{
    return (value > 0) - (value < 0);
}

int optind = 1;
int opterr = 1;
int optopt;
char *optarg;

int getopt(int argc, char *const argv[], const char *optstring)
{
    static int next_index = 0;
    const char *spec;
    int ch;

    if (optind <= 0 || optind > argc) {
        optind = 1;
        next_index = 0;
    }
    if (next_index == 0) {
        if (optind >= argc || argv[optind] == NULL ||
            argv[optind][0] != '-' || argv[optind][1] == '\0') {
            return -1;
        }
        if (argv[optind][1] == '-' && argv[optind][2] == '\0') {
            optind++;
            return -1;
        }
        next_index = 1;
    }
    ch = (unsigned char)argv[optind][next_index];
    spec = (ch == ':') ? NULL : strchr(optstring, ch);
    if (spec == NULL || ch == ':') {
        if (argv[optind][next_index + 1] == '\0') {
            optind++;
            next_index = 0;
        } else {
            next_index++;
        }
        optopt = ch;
        return '?';
    }
    if (spec[1] == ':') {
        if (argv[optind][next_index + 1] != '\0') {
            optarg = &argv[optind][next_index + 1];
            optind++;
        } else {
            optind++;
            if (optind >= argc) {
                next_index = 0;
                optopt = ch;
                return '?';
            }
            optarg = argv[optind];
            optind++;
        }
        next_index = 0;
    } else if (argv[optind][next_index + 1] == '\0') {
        optind++;
        next_index = 0;
    } else {
        next_index++;
    }
    return ch;
}

FILE *freopen(const char *path, const char *mode, FILE *stream)
{
    int fd;

    if (path == NULL || mode == NULL || stream == NULL) {
        return NULL;
    }
    if (stream->fd > 2) {
        v7_close(stream->fd);
    }
    if (mode[0] == 'w') {
        fd = v7_creat(path, 0644);
    } else if (mode[0] == 'r') {
        fd = v7_open(path, V7_O_RDONLY);
    } else {
        return NULL;
    }
    if (fd < 0) {
        stream->fd = -1;
        return NULL;
    }
    stream->fd = fd;
    stream->error = 0;
    stream->eof = 0;
    stream->unget = -1;
    return stream;
}

sighandler_t signal(int number, sighandler_t handler)
{
    return (sighandler_t)(long)v7_signal(number, (int)(long)handler);
}

int system(const char *command)
{
    static char shell_path[] = "/bin/sh";
    static char shell_flag[] = "-c";
    static char command_copy[1024];
    char *argv[4];
    int pid;
    int status = 0;

    if (command == NULL) {
        return 0;
    }
    snprintf(command_copy, sizeof(command_copy), "%s", command);
    argv[0] = shell_path;
    argv[1] = shell_flag;
    argv[2] = command_copy;
    argv[3] = NULL;
    pid = v7_fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        (void)v7_execve("/bin/sh", argv, NULL);
        v7_exit(127);
    }
    if (v7_wait(&status) < 0) {
        return -1;
    }
    return status;
}
