#define Stage "..\..\build\windows"
[Setup]
AppId=MAR2300
AppName=MAR2300
AppVersion={#Version}
AppPublisher=MAR2300
DefaultDirName={localappdata}\Programs\MAR2300
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableProgramGroupPage=yes
DisableDirPage=yes
UninstallDisplayIcon={app}\mar2300.ico
SetupIconFile={#Stage}\mar2300.ico
OutputDir=..\..\dist
OutputBaseFilename=mar2300-windows-x64
Compression=lzma2/fast
SolidCompression=yes

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"

[Files]
Source: "{#Stage}\runtime\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs
Source: "{#Stage}\mar2300.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "launch.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Stage}\cpu\*"; DestDir: "{app}\cpu"; Flags: ignoreversion recursesubdirs
Source: "{#Stage}\cpu.pth"; DestDir: "{app}\Lib\site-packages"; DestName: "backend.pth"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\MAR2300\MAR2300"; Filename: "{app}\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; IconFilename: "{app}\mar2300.ico"; WorkingDir: "{userdocs}"
Name: "{userdesktop}\MAR2300"; Filename: "{app}\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; IconFilename: "{app}\mar2300.ico"; WorkingDir: "{userdocs}"; Tasks: desktopicon

[Run]
Filename: "{app}\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; WorkingDir: "{userdocs}"; Description: "Запустить MAR2300"; Flags: nowait postinstall skipifsilent
