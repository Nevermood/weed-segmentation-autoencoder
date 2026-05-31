%% Скрипт splitDataset.m
% Этот скрипт загружает объединённый и предобработанный датастор ds,
% разделяет его на обучающую (80%) и валидационную (20%) выборки,
% сохраняет полученные датасторы и выводит примеры для визуальной проверки.

%% Если переменная ds отсутствует, загрузим её из файла preprocessedData.mat
if ~exist('ds','var')
    load('preprocessedData.mat','ds');
end

%% Определяем количество примеров с использованием imageDatastore
% Путь к папке с изображениями
imageFolder = fullfile('DataSet', 'weeds', 'weed50images');
imdsTemp = imageDatastore(imageFolder, 'FileExtensions', {'.png', '.jpg', '.jpeg'}, 'IncludeSubfolders', false);
numObservations = numel(imdsTemp.Files);

%% Разделяем индексы на обучающую и валидационную выборки (80% и 20%)
indices = randperm(numObservations);
numTrain = round(0.8 * numObservations);
trainIdx = indices(1:numTrain);
valIdx   = indices(numTrain+1:end);

%% Создаем подмножества комбинированного датастора с помощью subset
dsTrain = subset(ds, trainIdx);
dsVal   = subset(ds, valIdx);

%% Сохраняем полученные датасторы в файл для дальнейшего использования
save('splitDataset.mat', 'dsTrain', 'dsVal');

%% Выводим информацию о количестве примеров
fprintf('Количество обучающих примеров: %d\n', numTrain);
fprintf('Количество валидационных примеров: %d\n', numObservations - numTrain);

%% Для визуальной проверки выводим по одному примеру из обучающего и валидационного датасторов
reset(dsTrain);
reset(dsVal);

% Читаем один пример из обучающего датастора
dataTrain = read(dsTrain);
I_train = dataTrain{1};
C_train = dataTrain{2};

% Читаем один пример из валидационного датастора
dataVal = read(dsVal);
I_val = dataVal{1};
C_val = dataVal{2};

% Отобразим примеры: наложим маску на изображение для удобства восприятия
figure;
subplot(1,2,1);
imshow(labeloverlay(I_train, C_train));
title('Пример из обучающего датастора');

subplot(1,2,2);
imshow(labeloverlay(I_val, C_val));
title('Пример из валидационного датастора');
