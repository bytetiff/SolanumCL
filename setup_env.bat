@echo off
REM Скрипт настройки окружения для Windows
REM Автоматизирует создание виртуального окружения и установку зависимостей

echo ========================================
echo Настройка окружения проекта
echo ========================================
echo.

REM Проверка наличия Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ОШИБКА: Python не найден! Установите Python 3.9+ и добавьте в PATH.
    pause
    exit /b 1
)

echo [1/4] Проверка версии Python...
python --version
echo.

REM Создание виртуального окружения
echo [2/4] Создание виртуального окружения...
if exist venv (
    echo Виртуальное окружение уже существует. Пропуск...
) else (
    python -m venv venv
    echo Виртуальное окружение создано успешно!
)
echo.

REM Активация виртуального окружения
echo [3/4] Активация виртуального окружения...
call venv\Scripts\activate.bat
echo.

REM Обновление pip
echo [3.5/4] Обновление pip...
python -m pip install --upgrade pip
echo.

REM Установка зависимостей
echo [4/4] Установка зависимостей...
echo.
echo Выберите режим установки:
echo   1 - Базовый (для анализа дубликатов)
echo   2 - Полный (с PyTorch и Intel IPEX для обучения)
echo   3 - Пропустить установку
echo.
set /p choice="Ваш выбор (1/2/3): "

if "%choice%"=="1" (
    echo.
    echo Установка базовых зависимостей...
    pip install numpy pandas pillow scikit-learn tqdm imagehash matplotlib seaborn
    echo.
    echo Базовые зависимости установлены!
) else if "%choice%"=="2" (
    echo.
    echo Установка полного набора зависимостей...
    echo ВНИМАНИЕ: Для Intel Arc GPU потребуется дополнительная настройка!
    pip install -r requirements.txt
    echo.
    echo Все зависимости установлены!
) else (
    echo.
    echo Установка зависимостей пропущена.
)

echo.
echo ========================================
echo Настройка завершена!
echo ========================================
echo.
echo Для активации окружения используйте:
echo   venv\Scripts\activate
echo.
echo Для запуска анализа дубликатов:
echo   python analyze_duplicates.py
echo.
pause
