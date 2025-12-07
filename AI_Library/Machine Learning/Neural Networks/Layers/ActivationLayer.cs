using AI_Library.Machine_Learning.Neural_Networks.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
    public class ActivationLayer : ILayer
    {
        private Func<Value, Value> activation_func;
        public ActivationLayer(Func<Value, Value> _activation_func)
        {
            activation_func = _activation_func;
        }
        public List<Value> Forward(List<Value> x)
        {
            List<Value> output = new List<Value>();
            foreach (Value val in x) output.Add(activation_func(val));
            return output;
        }

        public List<Value> Parameters()
        {
            return new List<Value>();
        }
    }
}
