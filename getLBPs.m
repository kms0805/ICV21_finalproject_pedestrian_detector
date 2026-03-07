function features = getLBPs(imglist, cellsize)
% GETLBPS Extract LBP features from a list of images.
%   features = getLBPs(imglist, cellsize)

n = size(imglist, 1);
feat_dim = numel(extractLBPFeatures(imglist{1}, 'CellSize', cellsize));
features = zeros(n, feat_dim);
for i = 1:n
    features(i, :) = extractLBPFeatures(imglist{i}, 'CellSize', cellsize);
end
end
