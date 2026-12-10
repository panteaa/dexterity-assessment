; Inno Setup 6 script for the Windows installer. Run through packaging/build.py, which
; passes AppVersion, SourceDir (the folder PyInstaller made), OutputDir, OutputName and IconFile.
;
; Installs for the current user, without administrator rights, into
; %LOCALAPPDATA%\Programs\Dexterity Assessment (or for all users into Program Files
; when started as an administrator), with a Start menu entry and an uninstaller.
; Settings, results and model files live in %LOCALAPPDATA%\Dexterity Assessment, not in
; the program folder, and uninstalling leaves them there.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Dexterity Assessment"
#define AppExe AppName + ".exe"

[Setup]
; Identifies the app to Windows across versions, so a new version replaces the old one.
; Never change it.
AppId={{47F0DDB2-709F-4B3C-9517-BAD7DB9A5F95}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; A running copy locks its files, so the installer offers to close it first.
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Remove the previous version's program files so none are left next to the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
