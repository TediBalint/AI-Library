using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model
{
	public class MLP
	{
		private List<LinearLayer> layers;
		public MLP(int inputs, List<int> outputs, List<Func<Value, Value>>? activations = null)
		{
			List<int> layer_sizes = [inputs, .. outputs];
			layers = new List<LinearLayer>();
			for (int i = 0; i < outputs.Count; i++) layers.Add(new LinearLayer(layer_sizes[i], layer_sizes[i + 1], activations?[i] ?? Functional.ReLU));
		}
		public List<Value> Forward(List<Value> x)
		{
			foreach (LinearLayer layer in layers) x = layer.Forward(x);
			return x;
		}
		public List<Value> Parameters()
		{
			List<Value> parameters = new List<Value>();
			foreach (LinearLayer layer in layers) foreach (Value param in layer.Parameters()) parameters.Add(param);
			return parameters;
		}
	}
}
