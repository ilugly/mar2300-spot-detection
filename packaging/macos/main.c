// Keep the application process inside the bundle, including when started by Finder.
#include <Python.h>
#include <mach-o/dyld.h>
#include <limits.h>
#include <libgen.h>

static void check(PyStatus status) {
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
}

int main(int argc, char **argv) {
    char executable[PATH_MAX], home[PATH_MAX];
    uint32_t size = sizeof executable;
    if (_NSGetExecutablePath(executable, &size) != 0) return 1;
    char *contents = dirname_r(executable, home);
    if (!contents || !dirname_r(home, executable)) return 1;
    if (snprintf(home, sizeof home, "%s/Resources", executable) >= sizeof home) return 1;

    setenv("MAR_SPOTS_NATIVE_ICON", "1", 1);
    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.write_bytecode = 0;
    config.parse_argv = 0;
    int test = argc == 2 && !strcmp(argv[1], "--self-test");
    check(PyConfig_SetBytesString(&config, &config.home, home));
    check(PyConfig_SetBytesArgv(&config, test ? 1 : argc, argv));
    check(PyConfig_SetString(&config, &config.run_module,
                             test ? L"mar_spots._check" : L"mar_spots.gui"));
    check(Py_InitializeFromConfig(&config));
    PyConfig_Clear(&config);
    return Py_RunMain();
}
