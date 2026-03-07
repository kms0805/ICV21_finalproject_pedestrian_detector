function features = getHOGs(imglist, cellsize, blocksize)
% GETHOGS Extract HOG features from a list of images.
%   features = getHOGs(imglist, cellsize, blocksize)

n = size(imglist, 1);
feat_dim = numel(extractHOGFeatures(imglist{1}, 'CellSize', cellsize, 'BlockSize', blocksize));
features = zeros(n, feat_dim);
for i = 1:n
    features(i, :) = extractHOGFeatures(imglist{i}, 'CellSize', cellsize, 'BlockSize', blocksize);
end
end
