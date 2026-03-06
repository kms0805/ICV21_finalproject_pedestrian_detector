function [imglist, n] = getimglist_for_train(file_dir, h, w, is_pos)
% GETIMGLIST_FOR_TRAIN Load training images with center/random crop.
%   is_pos: 1 = positive (center crop), 0 = negative (10 random crops per image)

files = dir(file_dir);
files = files(3:end);
num_files = size(files, 1);

if is_pos
    n = num_files;
    imglist = cell(n, 1);
    for i = 1:num_files
        img = rgb2gray(imread(fullfile(file_dir, files(i).name)));
        crop_rect = centerCropWindow2d(size(img), [h w]);
        imglist{i} = imcrop(img, crop_rect);
    end
else
    crops_per_img = 10;
    n = num_files * crops_per_img;
    imglist = cell(n, 1);
    idx = 1;
    for j = 1:num_files
        img = rgb2gray(imread(fullfile(file_dir, files(j).name)));
        for k = 1:crops_per_img
            crop_rect = randomCropWindow2d(size(img), [h w]);
            imglist{idx} = imcrop(img, crop_rect);
            idx = idx + 1;
        end
    end
end
end
