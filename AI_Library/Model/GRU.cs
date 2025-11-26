using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Utils;

namespace AI_Library.Model
{
	public class GRU : Model
	{
		private LinearLayer Wr;
		private LinearLayer Wz;
		private LinearLayer Wh;
		private int hidden_features;

		public GRU(int in_features, int _hidden_features)
		{
			hidden_features = _hidden_features;
			Wr = new LinearLayer(in_features + hidden_features, hidden_features);
			Wz = new LinearLayer(in_features + hidden_features, hidden_features);
			Wh = new LinearLayer(in_features + hidden_features, hidden_features);
		}

		public List<Value> Forward(List<Value> x, List<Value> h_prev)
		{
			List<Value> concated = Functional.Concat(x, h_prev); // (in_features + hidden_features)
			List<Value> rt = Functional.Sigmoid(Wr.Forward(concated)); // (hidden_features)
			List<Value> zt = Functional.Sigmoid(Wz.Forward(concated)); // (hidden_fetures)
			List<Value> rt_h_prev = Functional.Mul(rt, h_prev); // (hidden_features)
			List<Value> _ht = Functional.Tanh(Wh.Forward(Functional.Concat(rt_h_prev, x))); // hidden_features
			List<Value> ht = Functional.Add(Functional.Mul(h_prev, (Functional.Sub([.. Enumerable.Repeat(1, hidden_features)], zt))), Functional.Mul(zt, _ht));
			return ht;
		}
	}
}
