using AI_Library.Model.Engine;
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
		private List<Layer> layers;
		public MLP(int inputs, List<int> outputs, List<Func<Value, Value>>? activations = null)
		{
			List<int> layer_sizes = [inputs, .. outputs];

			layers = new List<Layer>();
			for (int i = 0; i < outputs.Count; i++)
			{
				Func<Value, Value>? activation = null;
				if (i < outputs.Count - 1) activation = activations?[i] ?? Functional.ReLU;
				else activation = activations?[i] ?? Functional.Identity;
				layers.Add(new Layer(layer_sizes[i], layer_sizes[i + 1], activation));
			}
		}
		public List<Value> Run(List<Value> x)
		{
			foreach (Layer layer in layers) x = layer.Run(x);
			return x;
		}
		public List<Value> Parameters()
		{
			List<Value> parameters = new List<Value>();
			foreach (Layer layer in layers) foreach (Value param in layer.Parameters()) parameters.Add(param);
			return parameters;
		}
	}
}
