%% Скрипт combineAndPreprocess_logicalMasks.m

imageFolder = fullfile('DataSet', 'weeds', 'weed50images');
labelFolder = fullfile('DataSet', 'weeds', 'weed50masks');

% Исходные изображения (цветные)
imds = imageDatastore(imageFolder, ...
    'FileExtensions', {'.png', '.jpg', '.jpeg'}, ...
    'IncludeSubfolders', false);

% Если 1 = weed, 0 = background
classNames = ["weed","background"];
labelIDs   = [1, 0];  

pxds = pixelLabelDatastore(labelFolder, classNames, labelIDs, ...
    'FileExtensions', {'.png', '.jpg', '.jpeg'}, ...
    'IncludeSubfolders', false);

% Объединяем
ds = combine(imds, pxds);

% Ресайз и сохранение
targetSize = [256, 256];
ds = transform(ds, @(data) resizeData(data, targetSize));

% Пробуем прочитать одну пару
dataExample = read(ds);
imageExample = dataExample{1};
maskExample  = dataExample{2};  % это уже categorical, где pixel==1 -> 'weed'

figure;
subplot(1,2,1);
imshow(imageExample);
title('Пример изображения');

subplot(1,2,2);
imshow(labeloverlay(imageExample, maskExample));
title('Пример маски (оверлей)');

save('preprocessedData.mat','ds');

function dataOut = resizeData(dataIn, targetSize)
    I = dataIn{1};
    C = dataIn{2};
    Iout = imresize(I, targetSize);
    Cout = imresize(C, targetSize, 'nearest');
    dataOut = {Iout, Cout};
end
